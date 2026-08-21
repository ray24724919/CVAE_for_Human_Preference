from __future__ import print_function
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import tqdm
import matplotlib.pyplot as plt
import random

from cvae_model import CVAEShallow, device, plot_learning_curve


def scale_to_01(x):
    return (x + 1) / 2


def data_preprocess(x_path, y_path, score_path, length_path):
    score = np.loadtxt(score_path)
    score = scale_to_01(score)
    score[score > 0.5] = 1
    score[score < 0.5] = 0
    score = [torch.Tensor(i) for i in score.reshape(-1, 1)]

    length = np.loadtxt(length_path)
    x = np.loadtxt(x_path)
    x = [torch.Tensor(i) for i in x]

    y1_y2 = np.loadtxt(y_path)
    y1 = [torch.Tensor(y1_y2[i]) for i in range(0, len(y1_y2), 2)]
    y2 = [torch.Tensor(y1_y2[i]) for i in range(1, len(y1_y2), 2)]

    return x, y1, y2, score, length


x, y1, y2, score, length = data_preprocess(
    "../data/x_new3.csv", "../data/y1_y2_new2.csv", "../data/score_new3.csv", "../data/length_new3.csv"
)
data_size = 19578
input_dim = 1
condition_dim = int(2 * length[1] + length[0])

hidden_dim = 128
latent_dim = 5
z_count = 100
batch_size = 100
var_clip = 1000
mse_scale = 1

testing_size = 20
testing_time = 10
training_size = 1000

learner = CVAEShallow(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip, mse_scale).to(device)
filename = f"latent_dim_{latent_dim}_hidden_dim_{hidden_dim}_batch_size_{batch_size}_var_clip{var_clip}_mse_scale_{mse_scale}_"

losses = []
for t in tqdm.tqdm(range(data_size // batch_size + 1)):
    batch_y1 = torch.from_numpy(np.array(y1[t:t + batch_size])).to(torch.float32).to(device)
    batch_y2 = torch.from_numpy(np.array(y2[t:t + batch_size])).to(torch.float32).to(device)
    batch_score = torch.from_numpy(np.array(score[t:t + batch_size])).to(torch.float32).to(device)
    batch_x = torch.from_numpy(np.array(x[t:t + batch_size])).to(torch.float32).to(device)

    learner.optimizer.zero_grad()
    score_hat, mu, logvar = learner.forward(batch_score, batch_y1, batch_y2, batch_x)
    BCE, KLD = learner.loss_function(score_hat, batch_score, mu, logvar)
    loss = BCE + KLD
    loss.backward()
    learner.optimizer.step()
    losses.append(loss.item())

    swapped_score = torch.from_numpy(np.array([1 - i for i in score[t:t + batch_size]])).to(torch.float32).to(device)
    learner.optimizer.zero_grad()
    score_hat, mu, logvar = learner.forward(swapped_score, batch_y2, batch_y1, batch_x)
    BCE, KLD = learner.loss_function(score_hat, swapped_score, mu, logvar)
    loss = BCE + KLD
    loss.backward()
    learner.optimizer.step()
    losses.append(loss.item())

plot_learning_curve(losses, f"../results/plots/v6/{filename}", data_size // batch_size)

all_accuracy = []
for _ in range(testing_time):
    random_numbers = random.sample(range(training_size + 1, data_size), testing_size)
    y1_sample = torch.from_numpy(np.array([y1[i] for i in random_numbers])).to(torch.float32).to(device)
    y2_sample = torch.from_numpy(np.array([y2[i] for i in random_numbers])).to(torch.float32).to(device)
    score_sample = torch.from_numpy(np.array([score[i] for i in random_numbers])).to(torch.float32).to(device)
    x_sample = torch.from_numpy(np.array([x[i] for i in random_numbers])).to(torch.float32).to(device)

    condition = torch.cat([y1_sample, y2_sample, x_sample], dim=1)
    score_hat = []
    for c in condition:
        z = torch.randn(z_count, latent_dim).to(torch.float32).to(device)
        c_tiled = torch.tile(c, (z_count, 1))
        score_hat.append(torch.mean(learner.decode(z, c_tiled)).item())

    right_or_wrong = 0
    no_use = 0
    for i in range(testing_size):
        if (score_sample[i] > 0.5 and score_hat[i] > 0.5) or (score_sample[i] < 0.5 and score_hat[i] < 0.5):
            right_or_wrong += 1
        elif score_sample[i] == 0.5:
            no_use += 1
    all_accuracy.append(right_or_wrong / (testing_size - no_use) * 100)

mean_accuracy = np.mean(all_accuracy)
print(f"====> Testing set mean accuracy%: {mean_accuracy:.4f} %")

y1_all = torch.from_numpy(np.array(y1[:training_size])).to(torch.float32).to(device)
y2_all = torch.from_numpy(np.array(y2[:training_size])).to(torch.float32).to(device)
score_all = torch.from_numpy(np.array(score[:training_size])).to(torch.float32).to(device)
x_all = torch.from_numpy(np.array(x[:training_size])).to(torch.float32).to(device)

condition = torch.cat([y1_all, y2_all, x_all], dim=1)
score_hat = []
for c in condition:
    z = torch.randn(z_count, latent_dim).to(torch.float32).to(device)
    c_tiled = torch.tile(c, (z_count, 1))
    score_hat.append(torch.mean(learner.decode(z, c_tiled)).item())

right_or_wrong = 0
no_use = 0
for i in range(training_size):
    if (score_all[i] > 0.5 and score_hat[i] > 0.5) or (score_all[i] < 0.5 and score_hat[i] < 0.5):
        right_or_wrong += 1
    elif score_all[i] == 0.5:
        no_use += 1
train_accuracy = right_or_wrong / (training_size - no_use) * 100
print(f"====> Training set accuracy%: {train_accuracy:.4f} %")

torch.save(learner.state_dict(), f"../results/models/v5/{filename}_training_set_{int(train_accuracy)}.pth")
