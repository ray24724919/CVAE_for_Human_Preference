from __future__ import print_function
import torch
import torch.utils.data
from torch import nn
from torch.nn import functional as F
import torch.nn.init as init
from torch.nn.utils import clip_grad_norm_
import numpy as np
import tqdm
import matplotlib.pyplot as plt
import random

## output of decoder only have score, but input of encoder still have y1 + y2 + score(1)

device = torch.device("cpu")

score = np.loadtxt('score.csv')
score = [torch.Tensor(i) for i in score.reshape(-1,1)]
length = np.loadtxt('length.csv')
data_size = 19578
training_size = 16000
input_dim = int(2 * length[1] + 1) # y1 + y2 + score(1)
condition_dim = int(length[0]) # x:problem
output_dim = 1

x = np.loadtxt('x.csv')
x = [torch.Tensor(i) for i in x]

y1_y2 = np.loadtxt('y1_y2.csv')
y1 = []
y2 = []
for i in range(0, len(y1_y2), 2):
    y1.append(y1_y2[i])
    y2.append(y1_y2[i])

y1 = [torch.Tensor(i) for i in y1]
y2 = [torch.Tensor(i) for i in y2]


class CVAE(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count):
        super(CVAE, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count
        self.output_dim = output_dim

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        init.kaiming_uniform_(self.fc3.weight, nonlinearity='relu')
        init.constant_(self.fc3.bias, 0.0)
        self.fc4 = nn.Linear(hidden_dim, output_dim)

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def encode(self, y1, y2, score, c):
        x_start = torch.cat([y1, y2, score, c], dim = 1)
        x = F.relu(self.fc1(x_start))
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        logvar = torch.clamp(logvar, min=-100, max=100)
        return mu, logvar, x_start

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, c):
        z = torch.cat([z, c], dim = 1)
        z = F.relu(self.fc3(z)) #nan,occur
        x_hat = torch.sigmoid(self.fc4(z))
        return x_hat

    def forward(self, y1, y2, score, c):
        mu, logvar, x_start = self.encode(y1, y2, score, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar, x_start
    
    def loss_function(self, recon, score, mu, logvar):
        BCE = F.mse_loss(score, recon)
        #KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2)) # - logvar.exp())
        return BCE #+ KLD
    
    def train(self, y1, y2, score, x):
        y1 = torch.from_numpy(np.array(y1)).to(torch.float32).to(device)
        y2 = torch.from_numpy(np.array(y2)).to(torch.float32).to(device)
        score = torch.from_numpy(np.array(score)).to(torch.float32).to(device)
        c = torch.from_numpy(np.array(x)).to(torch.float32).to(device)
        
        i = 0
        while i <= 100:
            self.optimizer.zero_grad()
            recon, mu, logvar, x_start = self.forward(y1, y2, score, c)
            loss = self.loss_function(recon, score, mu, logvar)
            loss.backward()
            self.optimizer.step()
            if loss.item() <= 0.001:
                break
            i = i + 1
        return loss.item()
    
    def test(self, y1, y2, score, c):
        random_numbers = random.sample(range(training_size + 1, data_size), testing_size)
        y1_sample = []
        y2_sample = []
        score_sample = []
        c_sample = []
        for i in random_numbers:
            y1_sample.append(y1[i])
            y2_sample.append(y2[i])
            score_sample.append(score[i])
            c_sample.append(c[i])
        y1_sample = torch.from_numpy(np.array(y1_sample)).to(torch.float32).to(device)
        y2_sample = torch.from_numpy(np.array(y2_sample)).to(torch.float32).to(device)
        score_sample = torch.from_numpy(np.array(score_sample)).to(torch.float32).to(device)
        c_sample = torch.from_numpy(np.array(c_sample)).to(torch.float32).to(device)
        test_loss = 0
        test_loss_with_KL = 0
        right_or_wrong = 0
        with torch.no_grad():
            recon, mu, logvar, x_start = self.forward(y1_sample, y2_sample, score_sample, c_sample)
            test_loss += self.loss_function(self, recon, score, mu, logvar)
            # test_loss_with_KL += F.mse_loss(recon[:,-1], score_sample) - 0.5 * torch.sum(1 + logvar - mu.pow(2))
            for i in range(testing_size):
                print('True score:' + str(score[i]) + ' CVAE score' + str(recon[i,-1]))
                if (score[i] > 0 and recon[i,-1] > 0) or (score[i] < 0 and recon[i,-1] < 0) or (score[i] == 0 and recon[i,-1] == 0):
                    right_or_wrong += 1
        print('====> Test set loss: {:.4f}'.format(test_loss/testing_size))
        # print('====> Test set loss with KL divergence: {:.4f}'.format(test_loss_with_KL/testing_size))
        print('====> Test set accuracy%: {:.4f} %'.format(right_or_wrong/testing_size * 100))
    
    def plot_learning_curve(self, losses):
        plt.plot(np.arange(len(losses)), losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Learning Curve')
        plt.show()

def link(x):
    return 1.0 / (1.0 + np.exp(-x))

hidden_dim = input_dim
latent_dim = 2
z_count = 1000
batch_size = 40
testing_size = 10

learner = CVAE(input_dim, condition_dim, hidden_dim, latent_dim, z_count).to(device)
losses = []
for t in tqdm.tqdm(range(data_size//batch_size + 1)):
    loss = learner.train(y1[t:t+batch_size], y2[t:t+batch_size], score[t:t+batch_size], x[t:t+batch_size])
    losses.append(loss)
    print(loss)

filename = 'latent_dim_{}_hidden_dim_{}_batch_size_{}'.format(latent_dim, input_dim, batch_size)
torch.save(learner.state_dict(),'./models/'+ str(filename) +'.pth')
print(losses)
# learner.plot_learning_curve(losses)
learner.load_state_dict(torch.load('./models/'+ str(filename) +'.pth'))
learner.test(y1, y2, score, x)
