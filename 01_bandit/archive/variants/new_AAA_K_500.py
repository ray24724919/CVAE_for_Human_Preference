# coding: utf-8

# In[ ]:
#%%
import numpy as np
from tqdm import tqdm #進度條
from scipy.optimize import fsolve, minimize
from scipy.stats import norm
import time
import pickle
import zipfile
import os
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
##change float128 to longdouble by Ray
#------------------------------------------------------------------------------------------------------
device = torch.device("cpu")
theta = np.array([0.3, -0.5, 0.2, -0.7,-0.1]) # the true parameters theta_*
excelID = 0 # the ID number to differentiate different true parameters on recorded tables
numActions = 500 # K in the paper, the total number of arms
isTimeVary = True # if the value is True, then the contexts are generated in a time-varying way, 
# i.e., changes from round to round in one trial, otherwise the contexts are the same in one trial

numExps = 20 # total number of trials
T = int(1e3) # T in the paper, the total number(100) of rounds in one trial 
seed = 46 # seed setup for reproducibility
path = "./diff_K" # the directory to save the results
if np.linalg.norm(theta) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")
#------------------------------------------------------------------------------------------------------
methods = ["ucb_glm", "laplace_ts", "lin_bmle", "cvae"]
# the list of methdos that will be evaluated
numMethods = len(methods)
dictResults = {}
allRegrets = np.zeros((numMethods, numExps, T), dtype=float)  #3*5*100 array of [0.0]
allRunningTimes = np.zeros((numMethods, numExps, T), dtype=float)
np.random.seed(seed)
rewardSigma = 1
#------------------------------------------------------------------------------------------------------
def link(x):
    return 1.0 / (1.0 + np.exp(-x))  #sigmoid function (maps to [0,1])
def generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary): 
    if isTimeVary: #the contexts change from round to round within a single trial.
        contexts = np.random.multivariate_normal(contextMus, contextSigma,(numExps, T, numActions)) 
        #np.random.multivariate_normal: generate random data points that follow a Gaussian distribution in multiple dimensions.
        #np.random.multivariate_normal(mean, cov, sample size)
    else: #contexts remain the same throughout each trial.
        contexts = np.random.multivariate_normal(contextMus, contextSigma, (numExps, numActions))
    #print("context =")
    #print(contexts)
    temp = np.linalg.norm(contexts, ord=2, axis=-1) #ord = 2:calculating the L2 norm, 
    #print("temp =")
    #print(temp)
    contextsNorm = temp[..., np.newaxis]
    contexts = contexts / contextsNorm
    return contexts

def generate_rewards(theta, contexts, isTimeVary, T, rewardSigma):
    if isTimeVary:
        numExps, _, numActions, _ = contexts.shape
    else:
        numExps, numActions, _ = contexts.shape
    
    allRewards = np.zeros((numExps, T, numActions), dtype=float) 
    #print(allRewards)
    meanRewards = np.zeros((numExps, T, numActions), dtype=float)
    tempSigma = np.eye(numActions) * rewardSigma
    #print(tempSigma)
    for i in range(numExps):
        for j in range(T):
            tempContexts = contexts[i, j] if isTimeVary else contexts[i] #x^T_i ith row
            tempMus = np.array([link(np.dot(theta, context)) for context in tempContexts])
            meanRewards[i, j] = tempMus 
            #stores the computed expected rewards
            allRewards[i, j] = np.random.binomial(1, tempMus) 
            #generates actual rewards for each action based on a Bernoulli distribution using the expected rewards
    return meanRewards, allRewards

contextMus = np.zeros(len(theta))  
contextSigma = np.eye(len(theta)) * 10

allContexts = generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary) 
allMeanRewards, allRewards = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)
allRegrets = np.zeros((numMethods, numExps, T), dtype=float) 
allRunningTimes = np.zeros((numMethods, numExps, T), dtype=float)
#------------------------------------------------------------------------------------------------------
def ucb_glm_fun(x, contextsChosen, rewardsObserved, t):
    """
    Equation (6) in the paper: Provably Optimal Algorithms for Generalized Linear Contextual Bandits 
    :contextsChosen: the contexts of historically chosen arms
    :rewardsObserved: the observed rewards of historically chosen arms
    :t: current round index
    Returns: a function
    """
    rst = [0] 
    for i in range(t-1):
        rst += (rewardsObserved[i] - link(np.dot(x, contextsChosen[i]))) * contextsChosen[i]
    return rst
def ucb_glm(contextsChosen, rewardsObserved, contexts, A, t, tau, alpha):
    """
    Implementation of the Algorithm 1 in the paper: Provably Optimal Algorithms for Generalized Linear Contextual Bandits 
    :contextsChosen: the contexts of historically chosen arms
    :rewardsObserved: the observed rewards of historically chosen arms
    :contexts: the contexts of all arms in current round
    :A: the V_t in 
    :t: current round index
    :tau: the \tau in Algorithm 1
    :alpha: the \alpha in Algorithm 1
    Returns: the index of the arm with the largest index
    """
    if t <= tau:
        return int(np.random.choice(contexts.shape[0], 1)) #selected an arm uniformly at random
    indVals = np.zeros(contexts.shape[0]) #calculate the index values for each arm based on the UCB-GLM formula.
    #print(contexts.shape[1])
    thetaTuta = fsolve(func=ucb_glm_fun, x0=[0]*contexts.shape[1], args=(contextsChosen, rewardsObserved, t)) #x0: 5 trial
    #print(thetaTuta)
    A_inv = np.linalg.inv(A) #inverse martrix
    for i in range(contexts.shape[0]): #in 10 arms
        indVals[i] = np.dot(thetaTuta, contexts[i]) + alpha * np.sqrt(np.linalg.multi_dot([contexts[i], A_inv, contexts[i].T]))
    return np.argmax(indVals)

for expInd in tqdm(range(numExps)):
    # ucb_glm
    tau = numActions #10
    kappa = 0.1  # for logistic function
    delta = 0.1
    alpha = rewardSigma/kappa*np.sqrt(len(theta)/2*np.log(1+2*T/len(theta))+np.log(1/delta)) #paper eq.17
    A_ucb_glm = np.eye(len(theta)) #records the running time and regrets, initial is identical
    contextsChosen = []
    rewardsObserved = []
    for t in range(1, T+1):
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]  #(trial index,t round,10 contexts) 
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)

        mPos = methods.index("ucb_glm") #0
        startTime = time.time()
        arm = ucb_glm(contextsChosen, rewardsObserved, contexts, A_ucb_glm, t, tau, alpha)
        A_ucb_glm = np.add(A_ucb_glm, contexts[arm][:, np.newaxis] * contexts[arm])  
        duration = time.time()-startTime
        allRunningTimes[mPos][expInd][t-1] = duration
        allRegrets[mPos][expInd][t-1] =  maxMean - meanRewards[arm] 
        #The regret (the difference between the maximum possible reward and the obtained reward) for this round is calculated and recorded.
        rewardsObserved.append(rewards[arm]) #The chosen arm's observed reward is added to
        #print(rewardsObserved)
        contextsChosen.append(contexts[arm])#The chosen arm's context is added to the
        #print(contextsChosen)
#------------------------------------------------------------------------------------------------------
def laplace_ts_fun(x, ms, sigmas, rewardsObserved, contextsChosen):
    """
    The objective function to be minimized to find w in Algorithm 3 of the paper: 
    An Empirical Evaluation of Thompson Sampling
    Returns: a function
    """
    qs = np.array([1.0 / sigma for sigma in sigmas])
    rst = 0.5 * np.linalg.norm(qs * (x - ms)) ** 2 
    for i in range(len(contextsChosen)):
        rst += np.log(1.0 + np.exp(np.longdouble(-rewardsObserved[i] * np.dot(x, contextsChosen[i]))))
    return rst

def update_posterior(mus, sigmas, rewardsObserved, contextsChosen):
    """
    Update posterior based observed rewards and the context of pulled arm: the last two lines of Algorithm 3
    Returns: the updated mean and variance of the weights
    """
    if contextsChosen == []:
        return mus, sigmas
    contextsChosen = np.array(contextsChosen)
    res = minimize(fun=laplace_ts_fun, x0=[0]*len(mus), args=(mus, sigmas, rewardsObserved, contextsChosen))
    ws = res.x
    ps = np.array([np.reciprocal(1.0 + link(np.dot(-ws, context))) for context in contextsChosen])
    qs = np.array([1.0/sigmas[i] + np.sum(contextsChosen[:, i]**2 * ps * (1.0-ps)) for i in range(len(mus))])
    return ws, np.array([1.0 / q for q in qs])

def laplace_ts(contexts, mus, sigmas):
    """
    Implementation of the Algorithm 3 in the paper: An Empirical Evaluation of Thompson Sampling
    :mus[i]: posterior means w_i in the paper
    :sigmas[i]: posterior variance of w_i in the paper
    Returns: the index of the arm with the largest index
    """
    indVals = np.zeros(contexts.shape[0])
    covMat = np.diag(sigmas)
    for i in range(contexts.shape[0]):
        weights = np.random.multivariate_normal(mus, covMat)
        indVals[i] = link(np.dot(weights, contexts[i]))
    return np.argmax(indVals)

np.random.seed(seed)
# re-setup the seed to ensure the sample path for random algorithms are the same with above deterministic ones
allContexts_forSeedReset = generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary)
# re-generate the the contexts to ensure the sample path for random algorithms are the same with above deterministic ones
allMeanRewards_forSeedReset, allRewards_forSeedReset = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)
# re-generate the the rewards to ensure the sample path for random algorithms are the same with above deterministic ones
# all the rewards and contexts are only for fair comparison and will not be called later
for expInd in tqdm(range(numExps)):
    # laplace_ts
    lamda_ts = 1.0
    mus = [0] * len(theta)
    sigmas = [1.0 / lamda_ts] * len(theta)
    contextsChosen = []
    rewardsObserved = []
    for t in range(1, T+1):
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)

        mPos = methods.index("laplace_ts")
        startTime = time.time()
        arm = laplace_ts(contexts, mus, sigmas)
        mus, sigmas = update_posterior(mus, sigmas, rewardsObserved, contextsChosen)
        duration = time.time()-startTime
        allRunningTimes[mPos][expInd][t-1] = duration
        allRegrets[mPos][expInd][t-1] =  maxMean - meanRewards[arm]
        rewardsObserved.append(rewards[arm])
        contextsChosen.append(contexts[arm])
#------------------------------------------------------------------------------------------------------
def lin_bmle_fun(x, contextsChosen, curtContext, b, t, lamda):
    """
    Equation (15) of Algorithm 2 in the submitted paper
    Returns: a function
    """
    alpha_t = np.sqrt(t)
    rst = b - lamda * x + alpha_t * curtContext 
    for i in range(t-1):
        rst -= link(np.dot(x, contextsChosen[i])) * contextsChosen[i]
    return rst

def log_likelihood(contextsChosen, rewardsObserved, thetaTuta, t):
    """
    The \ell(F_t, \theta) in Line 140 of the submitted paper
    Returns: a scalar
    """
    L = -(t-1)*np.log(np.pi)/2.0
    for i in range(t-1):
        L -= 0.5*(np.dot(thetaTuta, contextsChosen[i]) - rewardsObserved[i])**2
    return L
        
def lin_bmle(contextsChosen, rewardsObserved, contexts, b, t, lamda, thetasGuess):
    """
    Implementation of Algorithm 2 of the submitted paper
    :contextsChosen: the contexts of historically chosen arms
    :rewardsObserved: the observed rewards of historically chosen arms
    :contexts: the contexts of all arms in current around
    :b: 
    :t: current round index
    :lamda: the \lambda in Algorithm 2 of the submitted paper
    :thetasGuess: the initial guess of the \theta_*, it can be arbitrary guess since the obejctive function is convex
    Returns: the index of the arm with the largest index
    """
    
    alpha_t = np.sqrt(t) # the \alpha_t in Algortihm 2
    eta_t = (1+np.log(t)) #\eta_t in the Algorithm 2
    indVals = np.zeros(contexts.shape[0])
    newThetasGuess = []
    for i in range(contexts.shape[0]):
        thetaTuta = fsolve(func=lin_bmle_fun, x0=thetasGuess[i], args=(contextsChosen, contexts[i], b, t, lamda))
        newThetasGuess.append(thetaTuta)
        L = log_likelihood(contextsChosen, rewardsObserved, thetaTuta, t)
        indVals[i] = L + eta_t * alpha_t * np.dot(thetaTuta, contexts[i]) - lamda * np.linalg.norm(thetaTuta) ** 2 / 2.0 
    return np.argmax(indVals), newThetasGuess

np.random.seed(seed)
# re-setup the seed to ensure the sample path for random algorithms are the same with above deterministic ones
allContexts_forSeedReset = generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary)
# re-generate the the contexts to ensure the sample path for random algorithms are the same with above deterministic ones
allMeanRewards_forSeedReset, allRewards_forSeedReset = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)
# re-generate the the rewards to ensure the sample path for random algorithms are the same with above deterministic ones
# all the rewards and contexts are only for fair comparison and will not be called later
for expInd in tqdm(range(numExps)):
    # lin_bmle
    b_bmle = np.zeros(len(theta))
    thetasGuess = [[0] * len(theta) for _ in range(numActions)]
    lamda = 1.0
    contextsChosen = []
    rewardsObserved = []
    for t in range(1, T+1):
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)
    
        mPos = methods.index("lin_bmle")
        startTime = time.time()
        arm, thetasGuess = lin_bmle(contextsChosen, rewardsObserved, contexts, b_bmle, t, lamda, thetasGuess)
        b_bmle = np.add(b_bmle, rewards[arm] * contexts[arm])
        duration = time.time()-startTime
        allRunningTimes[mPos][expInd][t-1] = duration
        allRegrets[mPos][expInd][t-1] =  maxMean - meanRewards[arm]
        rewardsObserved.append(rewards[arm])
        contextsChosen.append(contexts[arm])
#------------------------------------------------------------------------------------------------------

writer = SummaryWriter()

class CVAE(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count):
        super(CVAE, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.contextsChosen = []
        self.rewardsObserved = []

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def encode(self, x, c):
        x = torch.cat([x, c], dim = 1)
        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, c):
        z = torch.cat([z, c], dim = 1)
        z = F.relu(self.fc3(z))
        x_hat = torch.sigmoid(self.fc4(z))
        return x_hat

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c)
        return x_hat, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar):
        BCE = F.mse_loss(recon_x, x)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) ## 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        return BCE + KLD
    
    def choose_action(self, contexts):
        rewards = []
        for c in contexts:
            c = torch.from_numpy(c).unsqueeze(0).to(torch.float32).to(device)
            z = torch.randn(self.z_count, self.latent_dim).to(torch.float32).to(device)
            c = torch.tile(c, (self.z_count,1))
            rewards.append(torch.mean(self.decode(z, c)).item())
            
        return np.argmax(rewards), rewards
    
    def train(self, context, reward):
        self.rewardsObserved.append(np.array([reward]))
        self.contextsChosen.append(context)
        
        r = torch.from_numpy(np.array(self.rewardsObserved)).to(torch.float32).to(device)
        c = torch.from_numpy(np.array(self.contextsChosen)).to(torch.float32).to(device)
        
        i = 0
        while i <= 100:
            self.optimizer.zero_grad()
            x_recon, mu, logvar = self.forward(r, c)
            loss = self.loss_function(x_recon, r, mu, logvar)
            loss.backward()
            self.optimizer.step()
            if loss.item() <= 0.001:
                break
            i = i + 1
        return loss.item()

np.random.seed(seed)
# re-setup the seed to ensure the sample path for random algorithms are the same with above deterministic ones
allContexts_forSeedReset = generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary)
# re-generate the the contexts to ensure the sample path for random algorithms are the same with above deterministic ones
allMeanRewards_forSeedReset, allRewards_forSeedReset = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)
# re-generate the the rewards to ensure the sample path for random algorithms are the same with above deterministic ones
# all the rewards and contexts are only for fair comparison and will not be called later

input_dim = 1
condition_dim = len(theta)
hidden_dim = (input_dim+condition_dim)//2
latent_dim = 2
z_count = 1000



for expInd in tqdm(range(numExps)):
    learner = CVAE(input_dim, condition_dim, hidden_dim, latent_dim, z_count).to(device)
    regrets = []
    losses = []

    for t in range(1, T+1):
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)

        mPos = methods.index("cvae")
        startTime = time.time()
        arm, mean = learner.choose_action(contexts)
        loss = learner.train(contexts[arm], rewards[arm])
        losses.append(loss)
        writer.add_scalar('Loss/loss', loss, t)
        writer.add_scalar('Loss/mean_loss', np.mean(losses), t)
        duration = time.time()-startTime
        allRunningTimes[mPos][expInd][t-1] = duration
        allRegrets[mPos][expInd][t-1] =  maxMean - meanRewards[arm]
#------------------------------------------------------------------------------------------------------
cumRegrets = np.cumsum(allRegrets,axis=2)
meanRegrets = np.mean(cumRegrets,axis=1)
stdRegrets = np.std(cumRegrets,axis=1)
meanFinalRegret = meanRegrets[:,-1]
stdFinalRegret = stdRegrets[:,-1]
quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
finalRegretQuantiles = np.quantile(cumRegrets[:,:,-1], q=quantiles, axis=1)

cumRunningTimes = np.cumsum(allRunningTimes,axis=2)
meanRunningTimes = np.mean(cumRunningTimes,axis=1)
stdRunningTimes = np.std(cumRunningTimes,axis=1)
meanTime = np.sum(allRunningTimes, axis=(1,2))/(T*numExps)
stdTime = np.std(allRunningTimes, axis=(1,2))
runningTimeQuantiles = np.quantile(cumRunningTimes[:,:,-1], q=quantiles, axis=1)

for i in range(len(methods)):
    method = methods[i]
    dictResults[method] = {}
    dictResults[method]["allRegrets"] = np.copy(allRegrets[i])
    dictResults[method]["cumRegrets"] = np.copy(cumRegrets[i])
    dictResults[method]["meanCumRegrets"] = np.copy(meanRegrets[i])
    dictResults[method]["stdCumRegrets"] = np.copy(stdRegrets[i])
    dictResults[method]["meanFinalRegret"] = np.copy(meanFinalRegret[i])
    dictResults[method]["stdFinalRegret"] = np.copy(stdFinalRegret[i])
    dictResults[method]["finalRegretQuantiles"] = np.copy(finalRegretQuantiles[:,i])
    
    
    dictResults[method]["allRunningTimes"] = np.copy(allRunningTimes[i])
    dictResults[method]["cumRunningTimes"] = np.copy(cumRunningTimes[i])
    dictResults[method]["meanCumRunningTimes"] = np.copy(meanRunningTimes[i])
    dictResults[method]["stdCumRunningTimes"] = np.copy(stdRunningTimes[i])
    dictResults[method]["meanTime"] = np.copy(meanTime[i])
    dictResults[method]["stdTime"] = np.copy(stdTime[i])
    dictResults[method]["runningTimeQuantiles"] = np.copy(runningTimeQuantiles[:,i])

FileName = 'ID=' + str(excelID) + '_K_'+ str(numActions) +'seed' + str(seed)
with open(path + FileName + '.pickle', 'wb') as handle:
    pickle.dump(dictResults, handle, protocol=pickle.HIGHEST_PROTOCOL)

# print out the average cumulative regret all methods
with open(path + FileName + '.pickle', 'rb') as handle:
    dictResults = pickle.load(handle)
for method in dictResults:
    print (method, '--', dictResults[method]["meanFinalRegret"])
    
zipfile.ZipFile(path + FileName + '.zip', mode='w').write(path + FileName + '.pickle')

os.remove(path + FileName + '.pickle')
#------------------------------------------------------------------------------------------------------


# %%