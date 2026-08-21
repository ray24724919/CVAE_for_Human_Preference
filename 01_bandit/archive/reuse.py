import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import Counter
#---------------------
no_cuda = False
cuda_available = not no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if cuda_available else "cpu")

project_root = '/Users/raychen/Documents/CVAE/CVAE_with_contextual_bandit'
os.chdir(project_root)
#---------------------
THETA = np.array([0.3, -0.5, 0.2, -0.7,-0.1])
K = 10
Z_COUNT = 1000
T = 3002
#---------------------
if np.linalg.norm(THETA) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")
#---------------------
contextMus = np.zeros(len(THETA))
contextSigma = np.eye(len(THETA))
#---------------------
def link(x):
    return 1.0 / (1.0 + np.exp(-x))

def generate_norm_contexts(contextMus, contextSigma, K):
    
    contexts = np.random.multivariate_normal(contextMus, contextSigma, K) #(K,5)
    
    temp = np.linalg.norm(contexts, ord=2, axis=-1) 
    contextsNorm = temp[..., np.newaxis]
    contexts = contexts / contextsNorm

    return contexts

def generate_rewards(theta, contexts):  #return 0 or 1
    
    #RealRewards = np.zeros(K, dtype=float)
    
    meanRewards = np.array([link(np.dot(theta, contexts))])
    RealRewards = np.random.binomial(1, meanRewards)
    
    return RealRewards[0]

#---------------------
input_dim = 1
condition_dim = len(THETA)
hidden_dim = (input_dim+condition_dim)//2
latent_dim = 2
#---------------------
class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, c):
        c = torch.from_numpy(c)
        x = torch.tensor([x])
        x = torch.cat([x, c]).to(torch.float32)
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
        c = torch.from_numpy(c)
        z = torch.cat([z, c]).to(torch.float32)
        z = F.relu(self.fc3(z))
        x_hat = torch.sigmoid(self.fc4(z))
        return x_hat

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c)
        return x_hat, mu, logvar

def loss_function(recon_x, x, mu, logvar):
    #BCE = F.cross_entropy(recon_x, x)
    #BCE = F.binary_cross_entropy(recon_x, x)
    BCE = F.mse_loss(recon_x, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) ## 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    return BCE + KLD


def choose_action(mean_reward_with_context, k):
    temp = []
    for machine in range(k):
        temp.append(mean_reward_with_context[machine][0])
    max_index = np.argmax(temp)
    best_context = mean_reward_with_context[max_index][1]
    return max_index, best_context

def find_rank(rewards, index):
    sorted_rewards = np.sort(rewards)
    sorted_index, = np.where(np.isclose(sorted_rewards, rewards[index]))
    rank = len(rewards) - sorted_index[0]
    return rank

def count_elements(a):  #for plot
    counts = [0] * K
    for element in a:
        counts[element - 1] += 1
    return counts

model = CVAE().to(device)
model.load_state_dict(torch.load('./models/TRAINING_BATCH=150_of_150_T=3001_Z=1000_K=10.pth'))

optimizer = optim.Adam(model.parameters(), lr=1e-3)

TRAINING_BATCH = 20
TESTING_SIZE = TRAINING_BATCH * 3

ALL_DATA_BUFFER = []
REWARD_BUFFER = np.zeros(T)
CONTEXT_BUFFER = ([np.zeros(len(THETA))] *T )

TRAIN_LOSS_PLOT = []
DISTANCE_PLOT = []
RANK_PLOT = []

for t in range(0,T): #T
    
    CONTEXT = generate_norm_contexts(contextMus, contextSigma, K)
    mean_reward_with_context =[]  #用以儲存將z及context丟入decoder的結果(1000次），data形式為[[mean_reward_by_decoder,context_label]]
    all_mean_reward = []

    for machine in range(K):
        z = torch.randn(Z_COUNT, latent_dim) #產生Z_COUNT個長分布產生的z(1000次)

        for sample_z in range(0,Z_COUNT):
            reward_hat_Z_times = [] #儲存同一個context及1000個不同的z產生的reward
            reward_hat = model.decode(z[sample_z], CONTEXT[machine])
            reward_hat = reward_hat.detach().numpy()
            reward_hat_Z_times.append(reward_hat)
        #print(reward_hat_Z_times)
        MEAN = np.mean(reward_hat_Z_times) #1000個z之結果之平均
        mean_reward_with_context.append([MEAN, CONTEXT[machine]])
        all_mean_reward.append(MEAN)
    #print(mean_reward_with_context)

    max_index, best_context = choose_action(mean_reward_with_context, K)
    true_reward_by_best_context = generate_rewards(THETA, best_context) #take true reward(0 or 1) with best context by decoder

#-----------Testing-----------------------

    expect = [link(np.dot(THETA, context)) for context in CONTEXT]
    rank = find_rank(expect, max_index)
    RANK_PLOT.append(rank)
    distance = np.array(expect) - np.array(all_mean_reward)
    d = 0
    for x in range(len(distance)):
        d += np.sqrt(distance[x] ** 2) * 100 / K
        DISTANCE_PLOT.append(d)

    if (t % TESTING_SIZE == 0) :
        print(f'DECODER_TEST: {[t//TESTING_SIZE]}')
        print(f'Real_ expect: {expect}')
        print(f'Decoder: {all_mean_reward}')
        print(f'Distance: {d}, Rank: {rank}')
        print('------------------------------------------------------------------------------------------------------------------------')

    REWARD_BUFFER[t] = true_reward_by_best_context
    CONTEXT_BUFFER[t] = best_context
    ALL_DATA_BUFFER.append([true_reward_by_best_context, best_context])
    
#-----------Training-----------------------


    if (t % TRAINING_BATCH == 0) and (t != 0):

        model.train()
        train_loss = 0

        for i in range(t):

            optimizer.zero_grad()

            recon_reward, mu, logvar = model(REWARD_BUFFER[i],CONTEXT_BUFFER[i])
            loss = loss_function(recon_reward, torch.tensor([REWARD_BUFFER[i]], dtype=torch.float32, requires_grad=True), mu, logvar)
            train_loss += loss

            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        print(f'TRAINING_BATCH: [{t // TRAINING_BATCH}], Loss: {train_loss}')

        if ((t // TRAINING_BATCH) % 50 == 0) and ((t // TRAINING_BATCH) != 0):
            torch.save(model.state_dict(),'./models/'+
                       'TRAINING_BATCH='+str(t // TRAINING_BATCH)+'_of_'+ str(T // TRAINING_BATCH)+
                       '_T='+ str(T)+'_Z='+ str(Z_COUNT)+'_K='+str(K)+'.pth')
            
        train_loss = train_loss.detach().numpy()
        TRAIN_LOSS_PLOT.append(train_loss/t)

#-----------Plot-----------------------

plt.figure(1,figsize=(15.4, 4.8)) 
plt.plot(TRAIN_LOSS_PLOT)
plt.xlabel('TRAINING_BATCH')
plt.ylabel('LOSS')
plt.grid(True)
plt.savefig('train_curve/'+'T='+str(T)+'_Z='+ str(Z_COUNT)+'_K='+str(K)+'_BATCH_SIZE='+str(TRAINING_BATCH))

plt.figure(2,figsize=(15.4, 4.8)) 
plt.plot(DISTANCE_PLOT)
plt.xlabel('TESTING_ROUND')
plt.ylabel('Distance')
plt.grid(True)
plt.savefig('distance_curve/'+'T='+str(T)+'_Z='+ str(Z_COUNT)+'_K='+str(K)+'_BATCH_SIZE='+str(TRAINING_BATCH))

plt.figure(3,figsize=(15.4, 4.8)) 
plt.plot(RANK_PLOT)
plt.xlabel('TESTING_ROUND')
plt.ylabel('Rank')
plt.grid(True)
plt.savefig('rank_plot/'+'T='+str(T)+'_Z='+ str(Z_COUNT)+'_K='+str(K)+'_BATCH_SIZE='+str(TRAINING_BATCH))

a = count_elements(RANK_PLOT[:1001]) 
b = count_elements(RANK_PLOT[1001:2001])
c = count_elements(RANK_PLOT[2001:])
RANK = ['1','2','3','4','5','6','7','8','9','10']


plt.figure(4,figsize=(15.4, 4.8))
plt.subplot(131)
plt.bar(RANK,a)
#plt.xlabel('Result 1~1000')
plt.xlabel('Result 3001~4000')
plt.ylabel('Frequency')
plt.grid(True)
plt.subplot(132)
plt.bar(RANK,b)
#plt.xlabel('Result 1001~2000')
plt.xlabel('Result 4001~5000')
#plt.ylabel('Frequency')
plt.grid(True)
plt.subplot(133)
plt.bar(RANK,c)
#plt.xlabel('Result 2001~3000')
plt.xlabel('Result 5001~6000')
#plt.ylabel('Frequency')
plt.grid(True)
plt.tight_layout()
plt.savefig('compare/'+'T='+str(T)+'_Z='+ str(Z_COUNT)+'_K='+str(K)+'_BATCH_SIZE='+str(TRAINING_BATCH))
