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
    return meanRewards, allRewards #(2,100,8)
#---------------------
allContexts = generate_norm_contexts(contextMus, contextSigma, numExps, T, K, isTimeVary)
allMeanRewards, allRewards = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)
#---------------------
#拿出對應機器的預期rewards
rewards_for_machine = np.zeros((K, T * numExps), dtype=float)
for i in range(len(allRewards)):
    for j in range(i):
        for machine in range(j):
            rewards_for_machine[K][i*j] = allRewards[i][j][machine]

print(rewards_for_machine)



class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()
        
        self.fc1 = nn.Linear(794, 400) ##Fully Connected Layer
        self.fc21 = nn.Linear(400, 20)
        self.fc22 = nn.Linear(400, 20)  
        self.fc3 = nn.Linear(30, 400)
        self.fc4 = nn.Linear(400, 794)
       
    def to_Categorical(K):
        one_hot = np.eye(K)
        one_hot_tensor = torch.FloatTensor(one_hot)
        return one_hot_tensor
    
    def encode(self, rewards, K):
        rewards = torch.FloatTensor(rewards)
        K_label = self.to_Categorical(K)
        ##input contexts and machine label 的 one-hot vector connection
        con = torch.cat((rewards, K_label), 1)
        h1 = F.relu(self.fc1(con))
        return self.fc21(h1), self.fc22(h1)  ##means and variances

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5*logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)   ##z = µ(X) + Σ ^1/2(X) ∗ eps.
        else:
            return mu
        
    def decode(self, z, K):
        K_label = self.to_Categorical(K)
        con = torch.cat((z, K_label), 1)
        h3 = F.relu(self.fc3(con))
        return F.sigmoid(self.fc4(h3))
    
    def forward(self, x, K):
        mu, logvar = self.encode(x.view(-1, 784), K)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, K), mu, logvar
    
def loss_function(recon_x, x, mu, logvar):
    BCE = F.mse_loss(recon_x, x, reduction='mean')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) ## 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    return BCE + KLD

model = CVAE().to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)

def train(numExps): #input是meanrewards #meanRewards[i][j][k]的k其實就代表label了 #(2,100,8)
    
    model.train()
    train_loss = 0
    index = 0
    for k in range(len(allMeanRewards[i][j])):
        rewards = allMeanRewards[batch_idx].to(device)
        machine_ids = machine_ids[batch_idx].to(device)
        
        optimizer.zero_grad()
        
        recon_batch, mu, logvar = model(rewards, label)
        flat_data = data.view(-1, data.shape[2]*data.shape[3])
        y_condition = model.to_Categorical(label)
        con = torch.cat((flat_data, y_condition), 1)
        
        loss = loss_function(recon_batch, con, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

        if batch_idx % 10 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch,
                batch_idx * len(data),
                len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item() / len(data)))
        index = index + 1
        if index % 100 == 0:
            torch.save(model.state_dict(),'./model/'+str(index))
    print('====> Epoch: {} Average loss: {:.4f}'.format(
          epoch, train_loss / len(train_loader.dataset)))
    A.append(train_loss / len(train_loader.dataset))