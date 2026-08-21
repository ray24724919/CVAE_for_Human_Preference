import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import tqdm
import pickle
import os 

no_cuda = False
cuda_available = not no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if cuda_available else "cpu")

class ConditionalVAE(torch.nn.Module):

    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, lr, weight_decay):
        super(ConditionalVAE, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.lr = lr
        self.weight_decay = weight_decay

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.contextsChosen = []
        self.rewardsObserved = []
        self.optimizer = torch.optim.AdamW(params=self.parameters(), lr=lr, weight_decay=weight_decay)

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
            z = torch.normal(0, 0.1, size = (1,self.latent_dim)).to(torch.float32).to(device)
            c = torch.from_numpy(c).to(torch.float32).unsqueeze(0).to(torch.float32).to(device)
            rewards.append(self.decode(z, c).item())
        return np.argmax(rewards)

    def train(self, context, reward):
        self.rewardsObserved.append(np.array([reward]))
        self.contextsChosen.append(context)
        
        r = torch.from_numpy(np.array(self.rewardsObserved)).to(torch.float32).to(device)
        c = torch.from_numpy(np.array(self.contextsChosen)).to(torch.float32).to(device)
        
        i = 0
        while i <= 100:
            self.optimizer.zero_grad()
            pred, mu, logvar = self.forward(r, c)
            loss = self.loss_function(pred, r, mu, logvar)
            loss.backward()
            self.optimizer.step()
            if loss.item() <= 0.1:
                break
            i = i + 1

def link(x):
    return 1.0 / (1.0 + np.exp(-x))

def generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary):
    if isTimeVary:
        contexts = np.random.multivariate_normal(contextMus, contextSigma,(numExps, T, numActions))
    else:
        contexts = np.random.multivariate_normal(contextMus, contextSigma, (numExps, numActions))
    temp = np.linalg.norm(contexts, ord=2, axis=-1)
    contextsNorm = temp[..., np.newaxis]
    contexts = contexts / contextsNorm
    return contexts

def generate_rewards(theta, contexts, isTimeVary, T, rewardSigma):
    if isTimeVary:
        numExps, _, numActions, _ = contexts.shape
    else:
        numExps, numActions, _ = contexts.shape
    
    allRewards = np.zeros((numExps, T, numActions), dtype=float)
    meanRewards = np.zeros((numExps, T, numActions), dtype=float)
    tempSigma = np.eye(numActions) * rewardSigma
    for i in range(numExps):
        for j in range(T):
            tempContexts = contexts[i, j] if isTimeVary else contexts[i]
            tempMus = np.array([link(np.dot(theta, context)) for context in tempContexts])
            meanRewards[i, j] = tempMus
            allRewards[i, j] = np.random.binomial(1, tempMus)
    return meanRewards, allRewards

#------------------------------------------------------------------------------------------------------
theta = np.array([0.3, -0.5, 0.2, -0.7,-0.1]) # the true parameters theta_*
excelID = 0 # the ID number to differentiate different true parameters on recorded tables
numActions = 10 # K in the paper, the total number of arms
isTimeVary = True # if the value is True, then the contexts are generated in a time-varying way, 
# i.e., changes from round to round in one trial, otherwise the contexts are the same in one trial

numExps = 20 # total number of trials
T = int(1e3) # T in the paper, the total number of rounds in one trial
seed = 46 # seed setup for reproducibility
path = "" # the directory to save the results
if np.linalg.norm(theta) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")
#------------------------------------------------------------------------------------------------------
# the list of methdos that will be evaluated
np.random.seed(seed)
rewardSigma = 1
#------------------------------------------------------------------------------------------------------
contextMus = np.zeros(len(theta))
contextSigma = np.eye(len(theta)) * 10
allContexts = generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary)
allMeanRewards, allRewards = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)

learner = ConditionalVAE(input_dim = 1, condition_dim = len(theta), hidden_dim = 128, latent_dim = 20, lr = 0.1, weight_decay=0.001).to(device)

for expInd in tqdm.tqdm(range(numExps)):
    regrets = []
    for t in tqdm.tqdm(range(1, T+1)):
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)
        arm = learner.choose_action(contexts)
        learner.train(contexts[arm], rewards[arm])
        regrets.append(maxMean - meanRewards[arm])
    filename = 'regret_{}_isTimeVary_{}_episode_{}.pkl'.format('CVAE', isTimeVary, int(expInd))
    with open(os.path.join('record', filename), 'wb') as f:
        pickle.dump(regrets, f)
