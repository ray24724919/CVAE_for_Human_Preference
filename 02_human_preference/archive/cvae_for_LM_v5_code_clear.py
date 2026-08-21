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

device = torch.device("cuda")

def scale_to_01(x):
    return (x + 1) / 2

def data_preprocess( x, y, score, length):
    score = np.loadtxt(score)
    score = scale_to_01(score)
    for i in range(len(score)):
        if score[i] > 0.5:
            score[i] = 1 
        elif score[i] < 0.5:
            score[i] = 0 
    score = [torch.Tensor(i) for i in score.reshape(-1,1)]
    length = np.loadtxt(length)

    x = np.loadtxt(x)
    x = [torch.Tensor(i) for i in x]

    y1_y2 = np.loadtxt(y)
    y1 = []
    y2 = []
    for i in range(0, len(y1_y2), 2):
        y1.append(y1_y2[i])
        y2.append(y1_y2[i])
    y1 = [torch.Tensor(i) for i in y1]
    y2 = [torch.Tensor(i) for i in y2]

    return x, y1, y2, score, length

x, y1, y2, score, length = data_preprocess('x_new2.csv', 'y1_y2_new2.csv', 'score_new2.csv', 'length_new2.csv')
data_size = 19578
training_size = 16000
input_dim = 1
condition_dim = int(2 * length[1] + length[0])

class CVAE(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count,var_clip, mse_scale):
        super(CVAE, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count
        self.var_clip = var_clip
        self.mse_scale = mse_scale

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        # init.kaiming_uniform_(self.fc3.weight, nonlinearity='relu')
        # init.constant_(self.fc3.bias, 0.0)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def encode(self, score, y1, y2, x):
        condition = torch.cat([y1, y2, x], dim = 1)
        start = torch.cat([score, condition], dim = 1)
        start = F.relu(self.fc1(start))
        mu = self.fc_mu(start)
        logvar = self.fc_logvar(start)
        logvar = torch.clamp(logvar, min=-var_clip, max=var_clip)
        return mu, logvar, condition

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, condition):
        z = torch.cat([z, condition], dim = 1)
        z = F.relu(self.fc3(z)) 
        score_hat = torch.sigmoid(self.fc4(z))
        return score_hat

    def forward(self, score, y1, y2, x):
        mu, logvar, condition = self.encode(score, y1, y2, x)
        z = self.reparameterize(mu, logvar)
        score_hat = self.decode(z, condition)
        return score_hat, mu, logvar
    
    def loss_function(self, score_hat, score, mu, logvar):
        BCE = F.mse_loss(score, score_hat)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return mse_scale * BCE + KLD
    
    def train(self, y1, y2, score, x):
        y1 = torch.from_numpy(np.array(y1)).to(torch.float32).to(device)
        y2 = torch.from_numpy(np.array(y2)).to(torch.float32).to(device)
        score = torch.from_numpy(np.array(score)).to(torch.float32).to(device)
        x = torch.from_numpy(np.array(x)).to(torch.float32).to(device)
        
        i = 0
        while i <= 100:
            self.optimizer.zero_grad()
            score_hat, mu, logvar = self.forward(score, y1, y2, x)
            loss = self.loss_function(score_hat, score, mu, logvar)
            loss.backward()
            self.optimizer.step()
            if loss.item() <= 0.001:
                break
            i = i + 1
        return loss.item()
    
    def test(self, y1, y2, score, x):
        random_numbers = random.sample(range(training_size + 1, data_size), testing_size)
        y1_sample = []
        y2_sample = []
        score_sample = []
        x_sample = []
        for i in random_numbers:
            y1_sample.append(y1[i])
            y2_sample.append(y2[i])
            score_sample.append(score[i])
            x_sample.append(x[i])
        y1_sample = torch.from_numpy(np.array(y1_sample)).to(torch.float32).to(device)
        y2_sample = torch.from_numpy(np.array(y2_sample)).to(torch.float32).to(device)
        score_sample = torch.from_numpy(np.array(score_sample)).to(torch.float32).to(device)
        x_sample = torch.from_numpy(np.array(x_sample)).to(torch.float32).to(device)
        right_or_wrong = 0
        no_use_question = 0 
        score_hat = []
        #using old school way
        condition = torch.cat([y1_sample, y2_sample, x_sample], dim = 1)
        for i in condition:
            z = torch.randn(self.z_count, self.latent_dim).to(torch.float32).to(device)
            c = torch.tile(i, (self.z_count,1))
            score_hat.append(torch.mean(self.decode(z, c)).item())
        for i in range(testing_size):
            print('True score:' + str(score_sample[i].item()) + ' CVAE score:' + str(score_hat[i]))
            if (score_sample[i] > 0.5 and score_hat[i] > 0.5) or (score_sample[i] < 0.5 and score_hat[i] < 0.5):
                right_or_wrong += 1
            elif (score_sample[i] == 0.5):
                no_use_question += 1
        accuracy = right_or_wrong/(testing_size - no_use_question) * 100
        print('====> Test set accuracy%: {:.4f} %'.format(right_or_wrong/(testing_size - no_use_question) * 100))
        return accuracy
    
    def test_training_set(self, y1, y2, score, x):
        random_numbers = random.sample(range(0, data_size), training_size)
        y1_sample = []
        y2_sample = []
        score_sample = []
        x_sample = []
        for i in random_numbers:
            y1_sample.append(y1[i])
            y2_sample.append(y2[i])
            score_sample.append(score[i])
            x_sample.append(x[i])
        y1_sample = torch.from_numpy(np.array(y1_sample)).to(torch.float32).to(device)
        y2_sample = torch.from_numpy(np.array(y2_sample)).to(torch.float32).to(device)
        score_sample = torch.from_numpy(np.array(score_sample)).to(torch.float32).to(device)
        x_sample = torch.from_numpy(np.array(x_sample)).to(torch.float32).to(device)
        right_or_wrong = 0
        no_use_question = 0 
        score_hat = []
        #using old school way
        condition = torch.cat([y1_sample, y2_sample, x_sample], dim = 1)
        for i in condition:
            z = torch.randn(self.z_count, self.latent_dim).to(torch.float32).to(device)
            c = torch.tile(i, (self.z_count,1))
            score_hat.append(torch.mean(self.decode(z, c)).item())
        for i in range(testing_size):
            # print('True score:' + str(score_sample[i].item()) + ' CVAE score:' + str(score_hat[i]))
            if (score_sample[i] > 0.5 and score_hat[i] > 0.5) or (score_sample[i] < 0.5 and score_hat[i] < 0.5):
                right_or_wrong += 1
            elif (score_sample[i] == 0.5):
                no_use_question += 1
        accuracy = right_or_wrong/(testing_size - no_use_question) * 100
        print('====> Training set accuracy%: {:.4f} %'.format(accuracy))
        return accuracy
    
    
    def plot_learning_curve(self, losses,filename):
        plt.plot(np.arange(len(losses)), losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Learning Curve')
        plt.grid(True)
        plt.savefig('../results/plots/0411/'+str(filename))


hidden_dim = 100 #(input_dim + condition_dim)//2
latent_dim = 10
z_count = 100
batch_size = 80
var_clip = 1000
mse_scale = 100000

testing_size = 20
testing_time = 10
training_size = 1000

learner = CVAE(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip, mse_scale).to(device)
filename = 'latent_dim_{}_hidden_dim_{}_batch_size_{}_var_clip{}_mse_scale_{}_'.format(latent_dim, hidden_dim, batch_size, var_clip, mse_scale)
losses = []
for t in tqdm.tqdm(range(data_size//batch_size + 1)):
    loss = learner.train(y1[t:t+batch_size], y2[t:t+batch_size], score[t:t+batch_size], x[t:t+batch_size])
    losses.append(loss)
    loss = learner.train(y2[t:t+batch_size], y1[t:t+batch_size], [1 - i for i in score[t:t+batch_size]], x[t:t+batch_size])
    losses.append(loss)

learner.plot_learning_curve(losses, filename)
# learner.load_state_dict(torch.load(''))
# learner.load_state_dict(torch.load('../results/models/v4/'+ str(filename) + 'mean_accuracy_' + str(int(mean_accuracy)) +'.pth'))
all_accuracy = []
for i in range(testing_time):
    all_accuracy.append(learner.test(y1, y2, score, x))

mean_accuracy = np.mean(all_accuracy)
print('====> Testing set mean accuracy%: {:.4f} %'.format(mean_accuracy))
m = learner.test_training_set(y1, y2, score, x)
torch.save(learner.state_dict(),'../results/models/v5/'+ str(filename) + 'mean_accuracy_' + str(int(mean_accuracy)) + '_training_set_' + str(int(m)) + '.pth')

