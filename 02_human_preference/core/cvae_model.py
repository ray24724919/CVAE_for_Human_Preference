import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.nn import functional as F
import numpy as np
import tqdm
import matplotlib.pyplot as plt


device = torch.device("cuda")


class ScoreDataset(Dataset):
    def __init__(self, data_dir="../data", double_data=True):
        self.x = np.loadtxt(f"{data_dir}/x_new3.csv")
        self.y1 = np.loadtxt(f"{data_dir}/y1_new3.csv")
        self.y2 = np.loadtxt(f"{data_dir}/y2_new3.csv")
        raw_score = np.loadtxt(f"{data_dir}/score_new3.csv")

        scores = self.score_rerange(self.scale_to_01(raw_score))

        if double_data:
            self.question = np.r_[self.x, self.x]
            self.answer1 = np.r_[self.y1, self.y2]
            self.answer2 = np.r_[self.y2, self.y1]
            self.score = np.r_[scores, np.array([1 - i for i in scores])].reshape(-1, 1)
        else:
            self.question = self.x
            self.answer1 = self.y1
            self.answer2 = self.y2
            self.score = scores.reshape(-1, 1)

        self.n_samples = len(self.question)

    def scale_to_01(self, x):
        return (x + 1) / 2

    def score_rerange(self, score):
        s = score.copy()
        s[s > 0.5] = 1
        s[s < 0.5] = 0
        return s

    def __getitem__(self, index):
        return self.question[index], self.answer1[index], self.answer2[index], self.score[index]

    def __len__(self):
        return self.n_samples


class CVAEBase(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip, mse_scale=1):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count
        self.var_clip = var_clip
        self.mse_scale = mse_scale
        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def loss_function(self, score_hat, score, mu, logvar):
        BCE = F.mse_loss(score, score_hat)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return self.mse_scale * BCE, KLD

    def forward(self, score, y1, y2, x):
        mu, logvar, condition = self.encode(score, y1, y2, x)
        z = self.reparameterize(mu, logvar)
        score_hat = self.decode(z, condition)
        return score_hat, mu, logvar


class CVAEShallow(CVAEBase):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip):
        super().__init__(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip)
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, score, y1, y2, x):
        condition = torch.cat([y1, y2, x], dim=1)
        start = torch.cat([score, condition], dim=1).to(device).to(torch.float32)
        start = F.relu(self.fc1(start))
        mu = self.fc_mu(start)
        logvar = self.fc_logvar(start)
        logvar = torch.clamp(logvar, min=-self.var_clip, max=self.var_clip)
        return mu, logvar, condition

    def decode(self, z, condition):
        condition = condition.to(device).to(torch.float32)
        z = torch.cat([z, condition], dim=1)
        z = F.relu(self.fc3(z))
        score_hat = torch.sigmoid(self.fc4(z))
        return score_hat


class CVAEDeep(CVAEBase):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip):
        super().__init__(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip)
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu2 = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_logvar2 = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, input_dim)

    def encode(self, score, y1, y2, x):
        condition = torch.cat([y1, y2, x], dim=1)
        start = torch.cat([score, condition], dim=1).to(device).to(torch.float32)
        start = F.relu(self.fc1(start))
        mu = self.fc_mu2(F.relu(self.fc_mu1(start)))
        logvar_ = F.relu(self.fc_logvar1(start))
        logvar = self.fc_logvar2(logvar_)
        logvar = torch.clamp(logvar, min=-self.var_clip, max=self.var_clip)
        return mu, logvar, condition

    def decode(self, z, condition):
        condition = condition.to(device).to(torch.float32)
        z = torch.cat([z, condition], dim=1)
        z = F.relu(self.fc3(z))
        z = F.relu(self.fc4(z))
        score_hat = torch.sigmoid(self.fc5(z))
        return score_hat


def split_data(dataset, batch_size, test_split, shuffle_dataset=True, random_seed=420):
    indices = list(range(len(dataset)))
    split = int(np.floor(test_split * len(dataset)))
    if shuffle_dataset:
        np.random.seed(random_seed)
        np.random.shuffle(indices)
    train_indices, test_indices = indices[split:], indices[:split]
    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(train_indices))
    test_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(test_indices))
    return train_loader, test_loader


def train(model, dataloader, epochs, writer=None, tqdm_desc="Training"):
    losses = []
    for epoch in tqdm.tqdm(range(epochs), desc=tqdm_desc):
        for i, (question, answer1, answer2, score) in enumerate(dataloader):
            model.optimizer.zero_grad()
            score_hat, mu, logvar = model.forward(score, answer1, answer2, question)
            BCE, KLD = model.loss_function(score_hat, score.to(torch.float32).to(device), mu, logvar)
            loss = BCE + KLD
            losses.append(loss.item())
            if writer is not None:
                step = epoch * len(dataloader) + i
                writer.add_scalar("Loss/train", loss.item(), step)
                writer.add_scalar("BCE Loss/train", BCE.item(), step)
                writer.add_scalar("KLD Loss/train", KLD.item(), step)
            loss.backward()
            model.optimizer.step()
    return losses


def test(model, dataloader, z_count, latent_dim, fixed_z=False):
    true_predict = 0
    no_use_predict = 0
    total_round = 0
    z = torch.randn(z_count, latent_dim).to(torch.float32).to(device) if fixed_z else None
    for _, (question, answer1, answer2, score) in enumerate(dataloader):
        score_hat = []
        for i in range(len(question)):
            total_round += 1
            condition = torch.cat([answer1[i], answer2[i], question[i]]).to(device).to(torch.float32)
            if z is None:
                z_batch = torch.randn(z_count, latent_dim).to(torch.float32).to(device)
            else:
                z_batch = z
            c = torch.tile(condition, (z_count, 1))
            score_hat.append(torch.mean(model.decode(z_batch, c)).item())
            if (score[i] > 0.5 and score_hat[i] > 0.5) or (score[i] < 0.5 and score_hat[i] < 0.5):
                true_predict += 1
            elif score[i] == 0.5:
                no_use_predict += 1
    accuracy = true_predict / (total_round - no_use_predict) * 100 if total_round > no_use_predict else 0
    return accuracy


def plot_learning_curve(losses, save_path, epochs):
    plt.figure()
    plt.plot(np.arange(len(losses)), losses)
    plt.ylabel("Loss")
    plt.title(f"epochs = {epochs}")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
