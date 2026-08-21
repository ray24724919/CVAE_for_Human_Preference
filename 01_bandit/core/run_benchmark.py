import numpy as np
from tqdm import tqdm
from scipy.optimize import fsolve, minimize
import time
import pickle
import zipfile
import os
import torch
from torch import nn
from torch.nn import functional as F
import argparse

from cvae_model import CVAE, link, generate_norm_contexts, generate_rewards, DEFAULT_THETA

device = torch.device("cpu")


def ucb_glm_fun(x, contextsChosen, rewardsObserved, t):
    rst = [0]
    for i in range(t - 1):
        rst += (rewardsObserved[i] - link(np.dot(x, contextsChosen[i]))) * contextsChosen[i]
    return rst


def ucb_glm(contextsChosen, rewardsObserved, contexts, A, t, tau, alpha):
    if t <= tau:
        return int(np.random.choice(contexts.shape[0], 1))
    indVals = np.zeros(contexts.shape[0])
    thetaTuta = fsolve(func=ucb_glm_fun, x0=[0] * contexts.shape[1], args=(contextsChosen, rewardsObserved, t))
    A_inv = np.linalg.inv(A)
    for i in range(contexts.shape[0]):
        indVals[i] = np.dot(thetaTuta, contexts[i]) + alpha * np.sqrt(
            np.linalg.multi_dot([contexts[i], A_inv, contexts[i].T]))
    return np.argmax(indVals)


def laplace_ts_fun(x, ms, sigmas, rewardsObserved, contextsChosen):
    qs = np.array([1.0 / sigma for sigma in sigmas])
    rst = 0.5 * np.linalg.norm(qs * (x - ms)) ** 2
    for i in range(len(contextsChosen)):
        rst += np.log(1.0 + np.exp(np.longdouble(-rewardsObserved[i] * np.dot(x, contextsChosen[i]))))
    return rst


def update_posterior(mus, sigmas, rewardsObserved, contextsChosen):
    if not contextsChosen:
        return mus, sigmas
    contextsChosen = np.array(contextsChosen)
    res = minimize(fun=laplace_ts_fun, x0=[0] * len(mus), args=(mus, sigmas, rewardsObserved, contextsChosen))
    ws = res.x
    ps = np.array([np.reciprocal(1.0 + link(np.dot(-ws, context))) for context in contextsChosen])
    qs = np.array([1.0 / sigmas[i] + np.sum(contextsChosen[:, i] ** 2 * ps * (1.0 - ps)) for i in range(len(mus))])
    return ws, np.array([1.0 / q for q in qs])


def laplace_ts(contexts, mus, sigmas):
    indVals = np.zeros(contexts.shape[0])
    covMat = np.diag(sigmas)
    for i in range(contexts.shape[0]):
        weights = np.random.multivariate_normal(mus, covMat)
        indVals[i] = link(np.dot(weights, contexts[i]))
    return np.argmax(indVals)


def lin_bmle_fun(x, contextsChosen, curtContext, b, t, lamda):
    alpha_t = np.sqrt(t)
    rst = b - lamda * x + alpha_t * curtContext
    for i in range(t - 1):
        rst -= link(np.dot(x, contextsChosen[i])) * contextsChosen[i]
    return rst


def log_likelihood(contextsChosen, rewardsObserved, thetaTuta, t):
    L = -(t - 1) * np.log(np.pi) / 2.0
    for i in range(t - 1):
        L -= 0.5 * (np.dot(thetaTuta, contextsChosen[i]) - rewardsObserved[i]) ** 2
    return L


def lin_bmle(contextsChosen, rewardsObserved, contexts, b, t, lamda, thetasGuess):
    alpha_t = np.sqrt(t)
    eta_t = 1 + np.log(t)
    indVals = np.zeros(contexts.shape[0])
    newThetasGuess = []
    for i in range(contexts.shape[0]):
        thetaTuta = fsolve(func=lin_bmle_fun, x0=thetasGuess[i], args=(contextsChosen, contexts[i], b, t, lamda))
        newThetasGuess.append(thetaTuta)
        L = log_likelihood(contextsChosen, rewardsObserved, thetaTuta, t)
        indVals[i] = L + eta_t * alpha_t * np.dot(thetaTuta, contexts[i]) - lamda * np.linalg.norm(thetaTuta) ** 2 / 2.0
    return np.argmax(indVals), newThetasGuess


def run_experiment(args):
    print(f"Running benchmark: isTimeVary={args.is_time_vary}, loss={args.loss}, theta_id={args.theta_id}")

    theta = np.array(args.theta)
    if np.linalg.norm(theta) >= 1:
        raise ValueError("The L2-norm of theta is bigger than 1!")

    methods = ["ucb_glm", "laplace_ts", "lin_bmle"]
    if not args.only_baselines:
        methods.append("cvae")

    numMethods = len(methods)
    allRegrets = np.zeros((numMethods, args.num_exps, args.T), dtype=float)
    allRunningTimes = np.zeros((numMethods, args.num_exps, args.T), dtype=float)

    contextMus = np.zeros(len(theta))
    contextSigma = np.eye(len(theta)) * 10
    np.random.seed(args.seed)
    allContexts = generate_norm_contexts(contextMus, contextSigma, args.num_exps, args.T, args.num_actions, args.is_time_vary)
    allMeanRewards, allRewards = generate_rewards(theta, allContexts, args.is_time_vary, args.T, args.reward_sigma)

    # ucb_glm
    for expInd in tqdm(range(args.num_exps), desc="ucb_glm"):
        tau = args.num_actions
        kappa = 0.1
        delta = 0.1
        alpha = (args.reward_sigma / kappa * np.sqrt(len(theta) / 2 * np.log(1 + 2 * args.T / len(theta)) + np.log(1 / delta)))
        A_ucb_glm = np.eye(len(theta))
        contextsChosen = []
        rewardsObserved = []
        for t in range(1, args.T + 1):
            contexts = allContexts[expInd, t - 1, :] if args.is_time_vary else allContexts[expInd, :]
            rewards = allRewards[expInd, t - 1, :]
            meanRewards = allMeanRewards[expInd, t - 1, :]
            mPos = methods.index("ucb_glm")
            startTime = time.time()
            arm = ucb_glm(contextsChosen, rewardsObserved, contexts, A_ucb_glm, t, tau, alpha)
            A_ucb_glm = np.add(A_ucb_glm, contexts[arm][:, np.newaxis] * contexts[arm])
            duration = time.time() - startTime
            allRunningTimes[mPos][expInd][t - 1] = duration
            allRegrets[mPos][expInd][t - 1] = np.max(meanRewards) - meanRewards[arm]
            rewardsObserved.append(rewards[arm])
            contextsChosen.append(contexts[arm])

    # laplace_ts
    np.random.seed(args.seed)
    for expInd in tqdm(range(args.num_exps), desc="laplace_ts"):
        lamda_ts = 1.0
        mus = [0] * len(theta)
        sigmas = [1.0 / lamda_ts] * len(theta)
        contextsChosen = []
        rewardsObserved = []
        for t in range(1, args.T + 1):
            contexts = allContexts[expInd, t - 1, :] if args.is_time_vary else allContexts[expInd, :]
            rewards = allRewards[expInd, t - 1, :]
            meanRewards = allMeanRewards[expInd, t - 1, :]
            mPos = methods.index("laplace_ts")
            startTime = time.time()
            arm = laplace_ts(contexts, mus, sigmas)
            mus, sigmas = update_posterior(mus, sigmas, rewardsObserved, contextsChosen)
            duration = time.time() - startTime
            allRunningTimes[mPos][expInd][t - 1] = duration
            allRegrets[mPos][expInd][t - 1] = np.max(meanRewards) - meanRewards[arm]
            rewardsObserved.append(rewards[arm])
            contextsChosen.append(contexts[arm])

    # lin_bmle
    np.random.seed(args.seed)
    for expInd in tqdm(range(args.num_exps), desc="lin_bmle"):
        b_bmle = np.zeros(len(theta))
        thetasGuess = [[0] * len(theta) for _ in range(args.num_actions)]
        lamda = 1.0
        contextsChosen = []
        rewardsObserved = []
        for t in range(1, args.T + 1):
            contexts = allContexts[expInd, t - 1, :] if args.is_time_vary else allContexts[expInd, :]
            rewards = allRewards[expInd, t - 1, :]
            meanRewards = allMeanRewards[expInd, t - 1, :]
            mPos = methods.index("lin_bmle")
            startTime = time.time()
            arm, thetasGuess = lin_bmle(contextsChosen, rewardsObserved, contexts, b_bmle, t, lamda, thetasGuess)
            b_bmle = np.add(b_bmle, rewards[arm] * contexts[arm])
            duration = time.time() - startTime
            allRunningTimes[mPos][expInd][t - 1] = duration
            allRegrets[mPos][expInd][t - 1] = np.max(meanRewards) - meanRewards[arm]
            rewardsObserved.append(rewards[arm])
            contextsChosen.append(contexts[arm])

    # cvae
    if not args.only_baselines:
        input_dim = 1
        condition_dim = len(theta)
        hidden_dim = (input_dim + condition_dim) // 2
        np.random.seed(args.seed)
        for expInd in tqdm(range(args.num_exps), desc="cvae"):
            learner = CVAE(input_dim, condition_dim, hidden_dim, 2, args.z_count, loss_fn=args.loss).to(device)
            for t in range(1, args.T + 1):
                contexts = allContexts[expInd, t - 1, :] if args.is_time_vary else allContexts[expInd, :]
                rewards = allRewards[expInd, t - 1, :]
                meanRewards = allMeanRewards[expInd, t - 1, :]
                mPos = methods.index("cvae")
                startTime = time.time()
                arm, _ = learner.choose_action(contexts, return_rewards=True)
                learner.train_step(contexts[arm], rewards[arm], threshold=args.threshold)
                duration = time.time() - startTime
                allRunningTimes[mPos][expInd][t - 1] = duration
                allRegrets[mPos][expInd][t - 1] = np.max(meanRewards) - meanRewards[arm]

    # save results
    cumRegrets = np.cumsum(allRegrets, axis=2)
    meanRegrets = np.mean(cumRegrets, axis=1)
    stdRegrets = np.std(cumRegrets, axis=1)
    meanFinalRegret = meanRegrets[:, -1]
    stdFinalRegret = stdRegrets[:, -1]
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    finalRegretQuantiles = np.quantile(cumRegrets[:, :, -1], q=quantiles, axis=1)

    cumRunningTimes = np.cumsum(allRunningTimes, axis=2)
    meanRunningTimes = np.mean(cumRunningTimes, axis=1)
    stdRunningTimes = np.std(cumRunningTimes, axis=1)
    meanTime = np.sum(allRunningTimes, axis=(1, 2)) / (args.T * args.num_exps)
    stdTime = np.std(allRunningTimes, axis=(1, 2))
    runningTimeQuantiles = np.quantile(cumRunningTimes[:, :, -1], q=quantiles, axis=1)

    dictResults = {}
    for i, method in enumerate(methods):
        dictResults[method] = {
            "allRegrets": np.copy(allRegrets[i]),
            "cumRegrets": np.copy(cumRegrets[i]),
            "meanCumRegrets": np.copy(meanRegrets[i]),
            "stdCumRegrets": np.copy(stdRegrets[i]),
            "meanFinalRegret": np.copy(meanFinalRegret[i]),
            "stdFinalRegret": np.copy(stdFinalRegret[i]),
            "finalRegretQuantiles": np.copy(finalRegretQuantiles[:, i]),
            "allRunningTimes": np.copy(allRunningTimes[i]),
            "cumRunningTimes": np.copy(cumRunningTimes[i]),
            "meanCumRunningTimes": np.copy(meanRunningTimes[i]),
            "stdCumRunningTimes": np.copy(stdRunningTimes[i]),
            "meanTime": np.copy(meanTime[i]),
            "stdTime": np.copy(stdTime[i]),
            "runningTimeQuantiles": np.copy(runningTimeQuantiles[:, i]),
        }

    tag = "old" if args.is_time_vary is False else "new"
    FileName = f"ID={args.theta_id}_{tag}_seed_{args.seed}"
    os.makedirs(args.save_dir, exist_ok=True)
    path = os.path.join(args.save_dir, FileName)
    with open(path + ".pickle", "wb") as handle:
        pickle.dump(dictResults, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with open(path + ".pickle", "rb") as handle:
        loaded = pickle.load(handle)
    for method in loaded:
        print(f"{method} -- {loaded[method]['meanFinalRegret']}")

    zipfile.ZipFile(path + ".zip", mode="w").write(path + ".pickle")
    os.remove(path + ".pickle")


def main():
    parser = argparse.ArgumentParser(description="Benchmark: CVAE vs baselines on bandit")
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--num-exps", type=int, default=20)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--num-actions", type=int, default=10)
    parser.add_argument("--theta", type=float, nargs="+", default=[0.3, -0.5, 0.2, -0.7, -0.1])
    parser.add_argument("--theta-id", type=int, default=0)
    parser.add_argument("--reward-sigma", type=float, default=1)
    parser.add_argument("--is-time-vary", action="store_true", default=True)
    parser.add_argument("--no-time-vary", dest="is_time_vary", action="store_false")
    parser.add_argument("--loss", choices=["mse", "bce", "ce"], default="bce")
    parser.add_argument("--z-count", type=int, default=10000)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--only-baselines", action="store_true", default=False)
    parser.add_argument("--save-dir", type=str, default="../results/archive_pickles")
    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
