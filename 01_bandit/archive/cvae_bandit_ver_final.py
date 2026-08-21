import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
import numpy as np
import matplotlib.pyplot as plt
#---------------------
no_cuda = False
cuda_available = not no_cuda and torch.cuda.is_available()

device = torch.device("cuda" if cuda_available else "cpu")
#---------------------
#SEED = 42
THETA = np.array([0.3, -0.5, 0.2, -0.7,-0.1]) # the true parameters theta_*
K = 10 # K in the paper, the total number of arms, also condiction in cvae
EPOCH = 200 # total number of trials
T = 100 # T in the paper, the total number(100) of rounds in one trial 
isTimeVary = False # if the value is True, then the contexts are generated in a time-varying way, 
# i.e., changes from round to round in one trial, otherwise the contexts are the same in one trial
rewardSigma = 1
f = open('./results/' + 'T='+str(T)+'_EPOCH='+ str(EPOCH)+'_K='+str(K)+ ".txt", 'w')
#---------------------
if np.linalg.norm(THETA) >= 1: # this is to respect the assumption that ||theta_*|| <1 in the papers
    raise ValueError("The L2-norm of theta is bigger than 1!")
#---------------------
#torch.manual_seed(SEED)
#np.random.seed(SEED)
#---------------------
contextMus = np.zeros(len(THETA))  #[0. 0. 0. 0. 0.]
contextSigma = np.eye(len(THETA))  
#[[1.  0.  0.  0.  0.]
# [ 0. 1.  0.  0.  0.]
# [ 0.  0. 1.  0.  0.]
# [ 0.  0.  0. 1.  0.]
# [ 0.  0.  0.  0. 1.]]
#---------------------
def link(x):
    return 1.0 / (1.0 + np.exp(-x))  #sigmoid function (maps to [0,1])

def generate_norm_contexts(contextMus, contextSigma, T, K, isTimeVary): #contextMus: store the mean values 
    if isTimeVary: 
        contexts = np.random.multivariate_normal(contextMus, contextSigma,(T, K)) #(8,100,5)
        
    else: 
        contexts = np.random.multivariate_normal(contextMus, contextSigma, K) #(8,5)(8 machine,5 para.theta)
    
    temp = np.linalg.norm(contexts, ord=2, axis=-1) #ord = 2:calculating the L2 norm, axis = -1: 計算一台機器產生的五個context之norm
    #(2,8)
    #print("temp =")
    #print(temp)
    contextsNorm = temp[..., np.newaxis] #(8)->(8,1)
    #print(contextsNorm)
    contexts = contexts / contextsNorm #(8,5)
    #print('nor_con = ')
    #print(contexts)
    return contexts

def generate_rewards(theta, contexts, isTimeVary, T, rewardSigma):
    if isTimeVary:
        K, _, _ = contexts.shape
    else:
        K, _ = contexts.shape #(8,5)
    
    allRewards = np.zeros((T, K), dtype=float) #(100,8) 
    #meanRewards = np.zeros((T, K), dtype=float) #meanRewards[j][k]的k其實就代表label了
    #[100 rounds[八台機器]]
    #tempSigma = np.eye(K) * rewardSigma
    
    for j in range(T):
        tempContexts = contexts[j] if isTimeVary else contexts #x^T_i ith row
        meanRewards = np.array([link(np.dot(theta, context)) for context in tempContexts])
            # mu[(theta*)^T * context]
            # 代表八台機器預計會得到的獎勵
        #meanRewards[j] = tempMus #理論上每個 round(j) 產生值會相同 #?????
        allRewards[j] = np.random.binomial(1, meanRewards) #產生0,1 #真正得到的獎勵

    #拿出對應機器的預期rewards
    rewards_for_machine = np.zeros((K, T), dtype=float)

    for j in range(len(allRewards)): #8
        for machine in range(len(allRewards[1])): #100
            rewards_for_machine[machine][j] += allRewards[j][machine] 

    return meanRewards, rewards_for_machine #(100,8)
#---------------------
#Generate norm contexts

allContexts = generate_norm_contexts(contextMus, contextSigma, T, K, isTimeVary)
expext_reward_for_machine, _ = generate_rewards(THETA, allContexts, isTimeVary, T, rewardSigma)

print('====== Context of Machine ======',file=f)
for machine in range(K):
    print(f'Machine:[{machine}], Context: {allContexts[machine]}',file=f)
#---------------------
input_dim = T
hidden_dim = (T+K)//2
latent_dim = 20
condition_dim = K 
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
        self.fc4 = nn.Linear(hidden_dim, input_dim + condition_dim)

    def encode(self, x, c):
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
        z = torch.cat([z, c]).to(torch.float32)
        z = F.relu(self.fc3(z))
        x_hat_with_condition = torch.sigmoid(self.fc4(z))
        x_hat = x_hat_with_condition[:input_dim + condition_dim - K]
        return x_hat

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c)
        return x_hat, mu, logvar

def loss_function(recon_x, x, mu, logvar):
    #BCE = F.cross_entropy(recon_x, x)
    BCE = F.binary_cross_entropy(recon_x, x)
    #BCE = F.mse_loss(recon_x, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) ## 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    return BCE + KLD

model = CVAE().to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)

c = torch.eye(K, dtype=torch.float32)
#--------------
print('Training ========================>',file=f)

loss_plot = []
for epoch in range(0,EPOCH+1):

    _, rewards_for_machine = generate_rewards(THETA, allContexts, isTimeVary, T, rewardSigma)

    #for j in range(T):
    #    allRewards[j] = np.random.binomial(1, expext_reward_for_machine)

    #for j in range(len(allRewards)): #8
    #    for machine in range(len(allRewards[1])): #100
    #        rewards_for_machine[machine][j] += allRewards[j][machine]
    loss_cul = 0

    for machine in range(len(rewards_for_machine)):
        optimizer.zero_grad()
        x = torch.from_numpy(rewards_for_machine[machine]).to(torch.float32)  # Input data
        x_hat, mu, logvar = model(x, c[machine])
        x_exp = torch.tensor([expext_reward_for_machine[machine]] * T).to(torch.float32)
        #loss = loss_function(x_hat, x, mu, logvar)
        x_hat_label = torch.cat([x_hat, c[machine]]).to(torch.float32)
        x_exp_label = torch.cat([x_exp, c[machine]]).to(torch.float32)

        loss = loss_function(x_hat, x_exp, mu, logvar)
        loss_cul += loss
        loss.backward()
        optimizer.step()

    if epoch % 2 == 0:
        avg_loss = loss_cul.item()/(T*K)
        print(f'Epoch: [{epoch}], Loss: {avg_loss}',file=f)
        loss_plot.append(avg_loss)
    
    if (epoch % 100 == 0) and (epoch != 0):
        torch.save(model.state_dict(),'./model/'+'epoch_' + str(epoch)+'_in_'+ 'T='+str(T)+'_EPOCH='+ str(EPOCH)+'_K='+str(K))
#--------------
#sample
sample_count = 3
generated_samples = []
for machine in range(K):
    machine_samples = []
    for i in range(sample_count):
        with torch.no_grad():
            z = torch.randn(latent_dim)
            generated_rewards_for_Ttimes = model.decode(z, c[machine])
            generated_reward = generated_rewards_for_Ttimes.numpy()
            generated_reward = np.sum(generated_reward)/T
            machine_samples.append(generated_reward)
    generated_samples.append(machine_samples)

print('Sampling ========================>',file=f)
for machine in range(K):
    print(f'Machine: [{machine}], Expext Reward: {expext_reward_for_machine[machine]}, Generate Rewards: {generated_samples[machine]}',file=f)
#--------------
#plot
plt.plot(loss_plot)
plt.xlabel('Epoch')
plt.ylabel('LOSS')
plt.title('T='+str(T)+'_EPOCH='+ str(EPOCH)+'_K='+str(K))
plt.grid(True)
plt.savefig('train_curve/'+'T='+str(T)+'_EPOCH='+ str(EPOCH)+'_K='+str(K))
plt.show()
