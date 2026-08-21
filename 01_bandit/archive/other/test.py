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

#print(rewards_for_machine)
import matplotlib.pyplot as plt

# Example data (replace with your actual data)
epochs = [1, 2, 3, 4, 5]  # List of epoch numbers
loss_values = [0.5, 0.4, 0.3, 0.2, 0.1]  # List of corresponding loss values

# Plot the loss values
plt.figure(figsize=(8, 6))
plt.plot(epochs, loss_values, marker='o', linestyle='-')
plt.title('Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()