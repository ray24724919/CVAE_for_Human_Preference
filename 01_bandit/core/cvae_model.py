import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

device = torch.device("cpu")

class CVAE(nn.Module):
    def __init__(self, input_dim, condition_dim, hidden_dim, latent_dim, z_count, loss_fn="mse"):
        super(CVAE, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.z_count = z_count
        self.loss_fn = loss_fn

        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.fc3 = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.contextsChosen = []
        self.rewardsObserved = []

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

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

    def loss_function(self, recon_x, x, mu, logvar):
        if self.loss_fn == "bce":
            recon = F.binary_cross_entropy(recon_x, x)
        elif self.loss_fn == "ce":
            recon = F.cross_entropy(recon_x, x)
        else:
            recon = F.mse_loss(recon_x, x)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + KLD

    def choose_action(self, contexts, return_rewards=False):
        rewards = []
        for c in contexts:
            c_t = torch.from_numpy(c).unsqueeze(0).to(torch.float32).to(device)
            z = torch.randn(self.z_count, self.latent_dim).to(torch.float32).to(device)
            c_t = torch.tile(c_t, (self.z_count, 1))
            rewards.append(torch.mean(self.decode(z, c_t)).item())
        arm = np.argmax(rewards)
        return (arm, rewards) if return_rewards else arm

    def train_step(self, context, reward, threshold=0.001, max_iter=100):
        self.rewardsObserved.append(np.array([reward]))
        self.contextsChosen.append(context)

        r = torch.from_numpy(np.array(self.rewardsObserved)).to(torch.float32).to(device)
        c = torch.from_numpy(np.array(self.contextsChosen)).to(torch.float32).to(device)

        i = 0
        while i <= max_iter:
            self.optimizer.zero_grad()
            x_recon, mu, logvar = self.forward(r, c)
            loss = self.loss_function(x_recon, r, mu, logvar)
            loss.backward()
            self.optimizer.step()
            if loss.item() <= threshold:
                break
            i = i + 1
        return loss.item()


def link(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_norm_contexts(contextMus, contextSigma, numExps, T, numActions, isTimeVary):
    if isTimeVary:
        contexts = np.random.multivariate_normal(contextMus, contextSigma, (numExps, T, numActions))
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
    for i in range(numExps):
        for j in range(T):
            tempContexts = contexts[i, j] if isTimeVary else contexts[i]
            tempMus = np.array([link(np.dot(theta, context)) for context in tempContexts])
            meanRewards[i, j] = tempMus
            allRewards[i, j] = np.random.binomial(1, tempMus)
    return meanRewards, allRewards


DEFAULT_THETA = np.array([0.3, -0.5, 0.2, -0.7, -0.1])
