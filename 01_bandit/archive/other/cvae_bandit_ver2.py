from __future__ import print_function
import argparse
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from sklearn.preprocessing import LabelBinarizer
import numpy as np
from torch.autograd import Variable
import matplotlib.pyplot as plt

from tqdm import tqdm #進度條
from scipy.optimize import fsolve, minimize
from scipy.stats import norm
import time

project_root = '/Users/raychen/Documents/CVAE/CVAE_imp'
os.chdir(project_root)

no_cuda = False
cuda_available = not no_cuda and torch.cuda.is_available()

device = torch.device("cuda" if cuda_available else "cpu")
#---------------------
BATCH_SIZE = 64
#EPOCH = 100  =numExps?
SEED = 42
A = []
#---------------------
theta = np.array([0.3, -0.5, 0.2, -0.7,-0.1]) # the true parameters theta_*
excelID = 0 # the ID number to differentiate different true parameters on recorded tables
K = 8 # K in the paper, the total number of arms, also condiction in cvae
isTimeVary = False # if the value is True, then the contexts are generated in a time-varying way, 
# i.e., changes from round to round in one trial, otherwise the contexts are the same in one trial
numExps = 2 # total number of trials
T = int(1e2) # T in the paper, the total number(100) of rounds in one trial 
#---------------------
if np.linalg.norm(theta) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")
#---------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
rewardSigma = 1
#---------------------
contextMus = np.zeros(len(theta))  #[0. 0. 0. 0. 0.]
contextSigma = np.eye(len(theta))  #取eye:確保不同變數之間的相關性為0
#[[1.  0.  0.  0.  0.]
# [ 0. 1.  0.  0.  0.]
# [ 0.  0. 1.  0.  0.]
# [ 0.  0.  0. 1.  0.]
# [ 0.  0.  0.  0. 1.]]
#---------------------
def link(x):
    return 1.0 / (1.0 + np.exp(-x))  #sigmoid function (maps to [0,1])

def generate_norm_contexts(contextMus, contextSigma, numExps, T, K, isTimeVary): #contextMus: store the mean values 
    if isTimeVary: #the contexts change from round to round within a single trial.
        contexts = np.random.multivariate_normal(contextMus, contextSigma,(numExps, T, K)) 
        #np.random.multivariate_normal: generate random data points that follow a Gaussian distribution in multiple dimensions.
        #np.random.multivariate_normal(mean, cov, sample size)
    else: #contexts remain the same throughout each trial.
        contexts = np.random.multivariate_normal(contextMus, contextSigma, (numExps, K)) #(2,8,5)(2 trial,8 machine,5 para.theta)
        #[兩次測試[八台機器[某機器的五個reward weight]]]以多維常態分布產生
        #print(contexts) 
    
    temp = np.linalg.norm(contexts, ord=2, axis=-1) #ord = 2:calculating the L2 norm, axis = -1: 計算一台機器產生的五個context之norm
    #(2,8)
    #print("temp =")
    #print(temp)
    contextsNorm = temp[..., np.newaxis] #(2,8)->(2,8,1)
    #print(contextsNorm)
    contexts = contexts / contextsNorm #(2,8,5)
    #print('nor_con = ')
    #print(contexts)
    return contexts

def generate_rewards(theta, contexts, isTimeVary, T, rewardSigma):
    if isTimeVary:
        numExps, _, K, _ = contexts.shape
    else:
        numExps, K, _ = contexts.shape #(2,8,5)
    
    allRewards = np.zeros((numExps, T, K), dtype=float) #(2,100,8) 
    meanRewards = np.zeros((numExps, T, K), dtype=float) #meanRewards[i][j][k]的k其實就代表label了
    #[兩次測試[100 rounds[八台機器]]]
    tempSigma = np.eye(K) * rewardSigma

    for i in range(numExps):
        for j in range(T):
            tempContexts = contexts[i, j] if isTimeVary else contexts[i] #x^T_i ith row
            tempMus = np.array([link(np.dot(theta, context)) for context in tempContexts]) #(8,5)*(5,1)->(8,1) in matrix multi
            # mu[(theta*)^T * context]
            # 代表八台機器預計會得到的獎勵
            meanRewards[i][j] = tempMus #理論上每個 round(j) 產生值會相同
            allRewards[i][j] = np.random.binomial(1, tempMus) #產生0,1 #真正得到的獎勵
    return meanRewards, allRewards
#---------------------
allContexts = generate_norm_contexts(contextMus, contextSigma, numExps, T, K, isTimeVary)
allMeanRewards, allRewards = torch.FloatTensor(generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma))
#---------------------
# Define the CVAE architecture
class CVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, condition_dim):
        super(CVAE, self).__init__()

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, c):
        x = torch.cat([x, c], dim=1)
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
        z = torch.cat([z, c], dim=1)
        z = F.relu(self.fc3(z))
        x_hat = torch.sigmoid(self.fc4(z))
        return x_hat

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c)
        return x_hat, mu, logvar

# Hyperparameters
input_dim = allRewards.shape[-1]  # Input dimension
hidden_dim = 64  # Hidden layer dimension
latent_dim = 16  # Latent space dimension
condition_dim = K  # Dimension of the condition vector

# Initialize the CVAE model
cvae = CVAE(input_dim, hidden_dim, latent_dim, condition_dim)

# Define the loss function (e.g., the negative log-likelihood loss)
def loss_function(x_hat, x, mu, logvar):
    BCE = F.binary_cross_entropy(x_hat, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# Define an optimizer
optimizer = optim.Adam(cvae.parameters(), lr=0.001)

# Training loop
num_epochs = 1000
for epoch in range(num_epochs):
    optimizer.zero_grad()
    x = allRewards  # Input data
    c = torch.eye(K)  # One-hot condition vector for K machines
    x_hat, mu, logvar = cvae(x, c)
    loss = loss_function(x_hat, x, mu, logvar)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f'Epoch [{epoch}/{num_epochs}], Loss: {loss.item()}')

# Generating samples from the CVAE
with torch.no_grad():
    z = torch.randn(1, latent_dim)  # Sample a point from the latent space
    c = torch.eye(K)  # Condition for a specific machine
    generated_rewards = cvae.decode(z, c)
    print("Generated Rewards:")
    print(generated_rewards)
