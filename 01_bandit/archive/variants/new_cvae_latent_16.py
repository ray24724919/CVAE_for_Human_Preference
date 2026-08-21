import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import tqdm
import pickle
import os 
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms


# no_cuda = False
# cuda_available = not no_cuda and torch.cuda.is_available()
# device = torch.device("cuda" if cuda_available else "cpu")
device = torch.device("cpu")

# writer = SummaryWriter()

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

        self.best_context = []
        self.reward_of_best_context = []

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
        self.reward_of_best_context.append(np.array([reward]))
        self.best_context.append(context)
        
        r = torch.from_numpy(np.array(self.reward_of_best_context)).to(torch.float32).to(device)
        c = torch.from_numpy(np.array(self.best_context)).to(torch.float32).to(device)
        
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

theta = np.array([0.3, -0.5, 0.2, -0.7,-0.1])
K = 10
isTimeVary = True
numExps = 20
T = 1000
rewardSigma = 1
seed = 46

if np.linalg.norm(theta) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")

contextMus = np.zeros(len(theta))
contextSigma = np.eye(len(theta)) * 10
np.random.seed(seed)
allContexts = generate_norm_contexts(contextMus, contextSigma, numExps, T, K, isTimeVary)
allMeanRewards, allRewards = generate_rewards(theta, allContexts, isTimeVary, T, rewardSigma)

input_dim = 1
condition_dim = len(theta)
hidden_dim = (input_dim+condition_dim)//2
latent_dim = 16
z_count = 1000


for expInd in tqdm.tqdm(range(numExps)):
    learner = CVAE(input_dim, condition_dim, hidden_dim, latent_dim, z_count).to(device)
    regrets = []
    losses = []
    for t in tqdm.tqdm(range(1, T+1)):
        
        contexts = allContexts[expInd, t-1, :] if isTimeVary else allContexts[expInd, :]
        rewards = allRewards[expInd, t-1, :]
        meanRewards = allMeanRewards[expInd, t-1, :]
        maxMean = np.max(meanRewards)
        arm, mean = learner.choose_action(contexts)
        loss = learner.train(contexts[arm], rewards[arm])
        losses.append(loss)
        # writer.add_scalar('Loss/loss', loss, t)
        # writer.add_scalar('Loss/mean_loss', np.mean(losses), t)
        regrets.append(maxMean - meanRewards[arm])

    filename = 'regret_{}_isTimeVary_{}_episode_{}'.format('CVAE', isTimeVary, int(expInd))
    # torch.save(learner.state_dict(),'./models/'+ str(filename) +'.pth')
    with open(os.path.join('record_latent_16', filename +'.pkl'), 'wb') as f:
        pickle.dump(regrets, f)

    # with open(os.path.join('losses', filename +'.pkl'), 'wb') as f:
    #     pickle.dump(losses, f)