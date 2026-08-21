import argparse
import os
import pickle
import numpy as np
import tqdm
import torch

from cvae_model import CVAE, generate_norm_contexts, generate_rewards, DEFAULT_THETA

device = torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Parameterized CVAE bandit training")
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--num-exps", type=int, default=20)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--theta", type=float, nargs="+", default=[0.3, -0.5, 0.2, -0.7, -0.1])
    parser.add_argument("--reward-sigma", type=float, default=1)
    parser.add_argument("--time-vary", action="store_true", default=True)
    parser.add_argument("--no-time-vary", dest="time_vary", action="store_false")

    parser.add_argument("--z-count", type=int, default=1000)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--loss", choices=["mse", "bce", "ce"], default="mse")
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--save-dir", type=str, default="../results/records")
    parser.add_argument("--reset-per-episode", action="store_true", default=False)
    parser.add_argument("--no-reset-per-episode", dest="reset_per_episode", action="store_false")

    parser.add_argument("--tag", type=str, default="", help="optional tag for save path")
    args = parser.parse_args()

    theta = np.array(args.theta)
    if np.linalg.norm(theta) >= 1:
        raise ValueError("The L2-norm of theta is bigger than 1!")

    contextMus = np.zeros(len(theta))
    contextSigma = np.eye(len(theta)) * 10
    np.random.seed(args.seed)

    allContexts = generate_norm_contexts(contextMus, contextSigma, args.num_exps, args.T, args.K, args.time_vary)
    allMeanRewards, allRewards = generate_rewards(theta, allContexts, args.time_vary, args.T, args.reward_sigma)

    input_dim = 1
    condition_dim = len(theta)
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else (input_dim + condition_dim) // 2

    save_dir = args.save_dir
    if args.tag:
        save_dir = args.save_dir + "_" + args.tag
    os.makedirs(save_dir, exist_ok=True)

    for expInd in tqdm.tqdm(range(args.num_exps)):
        learner = CVAE(input_dim, condition_dim, hidden_dim, args.latent_dim, args.z_count, loss_fn=args.loss).to(device)
        regrets = []
        losses = []

        for t in tqdm.tqdm(range(1, args.T + 1), leave=False):
            contexts = allContexts[expInd, t - 1, :] if args.time_vary else allContexts[expInd, :]
            rewards = allRewards[expInd, t - 1, :]
            meanRewards = allMeanRewards[expInd, t - 1, :]
            maxMean = np.max(meanRewards)

            arm, reward_estimates = learner.choose_action(contexts, return_rewards=True)
            loss = learner.train_step(contexts[arm], rewards[arm], threshold=args.threshold, max_iter=args.max_iter)
            losses.append(loss)
            regrets.append(maxMean - meanRewards[arm])

        filename = f"regret_CVAE_isTimeVary_{args.time_vary}_episode_{expInd}"
        with open(os.path.join(save_dir, filename + ".pkl"), "wb") as f:
            pickle.dump(regrets, f)


if __name__ == "__main__":
    main()
