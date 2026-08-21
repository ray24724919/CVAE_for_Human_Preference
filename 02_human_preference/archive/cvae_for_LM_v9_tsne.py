import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.nn import functional as F
import numpy as np
import tqdm
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D


device = torch.device("cuda")

#from csv import data and scale score
class data_preprocess(Dataset):
    def __init__(self):  #numpy array
        self.question = np.r_[np.loadtxt('./csv/x_new3.csv'), np.loadtxt('./csv/x_new3.csv')]
        self.answer1 = np.r_[np.loadtxt('./csv/y1_new3.csv'), np.loadtxt('./csv/y2_new3.csv')]
        self.answer2 = np.r_[np.loadtxt('./csv/y2_new3.csv'), np.loadtxt('./csv/y1_new3.csv')]
        self.score = np.r_[self.score_rerange(self.scale_to_01(np.loadtxt('./csv/score_new3.csv'))),
            np.array([1 - i for i in self.score_rerange(self.scale_to_01(np.loadtxt('./csv/score_new3.csv')))])].reshape(-1,1)
        self.n_samples = len(self.question)

    def scale_to_01(self, x):
        return (x + 1) / 2
 
    def score_rerange(self, score):
        for i in range(len(score)):
            if score[i] > 0.5:
                score[i] = 1 
            elif score[i] < 0.5:
                score[i] = 0 
        return score

    def __getitem__(self, index):
        return self.question[index], self.answer1[index], self.answer2[index], self.score[index]

    def __len__(self):
        return self.n_samples

#CVAE class
class CVAE(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip):
        super(CVAE, self).__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count
        self.var_clip = var_clip

        # Encoder layers
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu2 = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_logvar2 = nn.Linear(hidden_dim, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, input_dim)

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def encode(self, score, y1, y2, x):
        condition = torch.cat([y1, y2, x], dim = 1)
        start = torch.cat([score, condition], dim = 1).to(device).to(torch.float32)
        start = F.relu(self.fc1(start))
        mu_ = F.relu(self.fc_mu1(start))
        mu = self.fc_mu2(mu_)
        logvar_ = F.relu(self.fc_logvar1(start))
        logvar = self.fc_logvar2(logvar_)
        logvar = torch.clamp(logvar, min=-self.var_clip, max=self.var_clip)
        return mu, logvar, condition

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, condition):
        condition = condition.to(device).to(torch.float32)
        z = torch.cat([z, condition], dim = 1)
        z_ = F.relu(self.fc3(z))
        z_ = F.relu(self.fc4(z_))
        score_hat = torch.sigmoid(self.fc5(z_))
        return score_hat

    def forward(self, score, y1, y2, x):
        mu, logvar, condition = self.encode(score, y1, y2, x)
        z = self.reparameterize(mu, logvar)
        score_hat = self.decode(z, condition)
        return score_hat, mu, logvar
    
    def loss_function(self, score_hat, score, mu, logvar):
        BCE = F.mse_loss(score, score_hat)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return BCE , KLD

#split data to train_dataloader and test_dataloader 
def split_data(dataset, batch_size, test_split, shuffle_dataset, random_seed):
    indices = list(range(len(dataset)))
    split = int(np.floor(test_split * len(dataset)))
    if shuffle_dataset:
        np.random.seed(random_seed)
        np.random.shuffle(indices)
    train_indices, test_indices = indices[split:], indices[:split]
    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(train_indices))
    test_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(test_indices))
    return train_loader, test_loader

#training
def train(model, dataloader, epochs):
    losses = []
    for epoch in tqdm.tqdm(range(epochs)):
        latent_all, score_all, cvae_score_all = [], [], []
        for i, (question, answer1, answer2, score) in enumerate(dataloader): #245
            model.optimizer.zero_grad()
            score_hat, mu, logvar = model.forward(score, answer1, answer2, question)
            save_latent(mu, score, score_hat, latent_all, score_all, cvae_score_all)
            BCE, KLD = model.loss_function(score_hat, torch.from_numpy(np.array(score)).to(torch.float32).to(device), mu, logvar)
            # if ((epoch+1)%3 == 0):
            #     if (i+1==len(dataloader)):
            #         plot_tsne(mu, score, epoch, i, 'True score')
            #         plot_tsne(mu, score_hat, epoch, i, 'CVAE score')
            loss = BCE + KLD
            losses.append(loss.item())
            writer.add_scalar('Loss/train', loss.item(), epoch*len(dataloader)+i)
            writer.add_scalar('BCE Loss/train', BCE.item(), epoch*len(dataloader)+i)
            writer.add_scalar('KLD Loss/train', KLD.item(), epoch*len(dataloader)+i)
            loss.backward()
            model.optimizer.step()
        if ((epoch+1)%3 == 0):
            training_set_accuracy = test(model, train_loader)
            testing_set_accuracy = test(model, test_loader)
            print('====> Training Set Accuracy%: {:.2f} %'.format(training_set_accuracy))
            print('====> Testing set Accuracy%: {:.2f} %'.format(testing_set_accuracy))
        # if ((epoch+1)%3 == 0):
        plot_tsne_all(latent_all, score_all, epoch, 'True score')
        plot_tsne_all(latent_all, cvae_score_all, epoch, 'CVAE score')
    return losses

#testing
def test(model, dataloader):
    true_predict = 0
    no_use_predict = 0
    total_round = 0
    z = torch.randn(z_count, latent_dim).to(torch.float32).to(device)
    for _, (question, answer1, answer2, score) in enumerate(dataloader):
        score_hat = []
        for i in range(len(question)):
            total_round += 1
            condition = torch.cat([answer1[i], answer2[i], question[i]]).to(device).to(torch.float32)
            c = torch.tile(condition, (z_count,1))
            score_hat.append(torch.mean(model.decode(z, c)).item())
            if (score[i] > 0.5 and score_hat[i] > 0.5) or (score[i] < 0.5 and score_hat[i] < 0.5):
                true_predict += 1
            elif (score[i] == 0.5):
                no_use_predict += 1
    accuracy = true_predict/(total_round - no_use_predict) * 100
    return accuracy

#plot function
def plot_learning_curve(losses, filename, epochs):
    plt.plot(np.arange(len(losses)), losses)
    plt.ylabel('Loss')
    plt.title('epochs = {}'.format(int(epochs)))
    plt.grid(True)
    plt.savefig('./plot_8/'+str(filename))

def save_latent(latent, score, cvae_score, latent_all, score_all, cvae_score_all):
    latent_list = latent.detach().cpu().numpy().tolist()
    score_list = score.detach().cpu().numpy().tolist()
    cvae_score_list = cvae_score.detach().cpu().numpy().tolist()
    latent_all.extend(latent_list)
    score_all.extend(score_list)
    cvae_score_all.extend(cvae_score_list)

def plot_tsne(latent, score, epoch, i, which_score):
    latent = latent.detach().cpu().numpy()
    score = score.detach().cpu().numpy()
    for i in range(len(score)):
        if score[i] > 0.5:
            score[i] = 1 
        elif score[i] < 0.5:
            score[i] = 0
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(latent)
    plt.figure(figsize=(10, 6))
    colors = ['blue' if label == 0 else 'red' if label == 1 else 'purple' for label in score]
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=colors, alpha=0.9)
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Score 0'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=10, label='Score 0.5'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Score 1')]
    plt.title(str(which_score)+', epoch='+str(epoch+1)+', dataloader_'+str(i+1))
    plt.xlabel('t-SNE axis 1')
    plt.ylabel('t-SNE axis 2')
    plt.grid(True)
    plt.legend(handles=legend_elements)
    plt.savefig('./plot_tsne/'+str(filename)+'_'+str(which_score)+'_epoch'+str(epoch+1)+'_dataloader_'+str(i+1)+'_'+str(which_score))

def plot_tsne_all(latent, score, epoch, which_score):
    latent = np.array(latent)
    score = np.array(score)
    for i in range(len(score)):
        if score[i] > 0.5:
            score[i] = 1 
        elif score[i] < 0.5:
            score[i] = 0
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(latent)
    plt.figure(figsize=(10, 6))
    colors = ['blue' if label == 0 else 'red' if label == 1 else 'purple' for label in score]
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=colors, alpha=0.9, marker='o', s=1)
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Score 0'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=10, label='Score 0.5'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Score 1')]
    plt.title(str(which_score)+', epoch='+str(epoch+1))
    plt.xlabel('t-SNE axis 1')
    plt.ylabel('t-SNE axis 2')
    plt.grid(True)
    plt.legend(handles=legend_elements)
    plt.savefig('./plot_tsne_all/'+str(filename)+'_'+str(which_score)+'_epoch'+str(epoch+1)+'_'+str(which_score))

#hyperparameters
epochs = 12
batch_size = 128
hidden_dim = 128
latent_dim = 2
test_split = 0.2
random_seed = 420

var_clip = 1000
z_count = 100


filename = 'epochs_{}_batch_size_{}_hidden_dim_{}_latent_dim_{}'.format(
    epochs, batch_size, hidden_dim, latent_dim)
writer = SummaryWriter("./record_9/"+ str(filename))

input_dim = len(data_preprocess().score[0]) #1
condition_dim = 3*len(data_preprocess().question[0]) #384*3

model = CVAE(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip).to(device)

#dataloder
train_loader, test_loader = split_data(dataset=data_preprocess(), batch_size=batch_size,
                                        test_split=test_split, shuffle_dataset=True, random_seed=random_seed)
all_dataloader = DataLoader(dataset=data_preprocess(), batch_size=batch_size, shuffle=True)

#training and save dict
losses = train(model, train_loader, epochs = epochs)
# plot_learning_curve(losses, filename, epochs)
torch.save(model.state_dict(),'./models_9/'+ str(filename) + '.pth')

#testing accuracy
training_set_accuracy = test(model, train_loader)
testing_set_accuracy = test(model, test_loader)
print(str(filename))
print('====> Training Set Accuracy%: {:.2f} %'.format(training_set_accuracy))
print('====> Testing set Accuracy%: {:.2f} %'.format(testing_set_accuracy))