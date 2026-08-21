import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D

from cvae_model import CVAEDeep, ScoreDataset, split_data, train, test, device

DOUBLE_DATA = True
EPOCHS = 12
BATCH_SIZE = 128
HIDDEN_DIM = 128
LATENT_DIM = 2
TEST_SPLIT = 0.2
VAR_CLIP = 1000
Z_COUNT = 100
RANDOM_SEED = 420
WRITER_DIR = "./record_9/"
SAVE_DIR = "../results/models/v9/"
TSNE_DIR = "../results/plots/tsne_all/"

filename = f"epochs_{EPOCHS}_batch_size_{BATCH_SIZE}_hidden_dim_{HIDDEN_DIM}_latent_dim_{LATENT_DIM}"
writer = SummaryWriter(WRITER_DIR + filename)

dataset = ScoreDataset(double_data=DOUBLE_DATA)
input_dim = len(dataset.score[0])
condition_dim = 3 * len(dataset.question[0])

model = CVAEDeep(input_dim, condition_dim, HIDDEN_DIM, LATENT_DIM, Z_COUNT, VAR_CLIP).to(device)

train_loader, test_loader = split_data(dataset, BATCH_SIZE, TEST_SPLIT, random_seed=RANDOM_SEED)


def save_latent(latent, score, cvae_score, latent_all, score_all, cvae_score_all):
    latent_all.extend(latent.detach().cpu().numpy().tolist())
    score_all.extend(score.detach().cpu().numpy().tolist())
    cvae_score_all.extend(cvae_score.detach().cpu().numpy().tolist())


def plot_tsne_all(latent, score, epoch, which_score):
    latent = np.array(latent)
    score = np.array(score)
    score_bin = np.where(score > 0.5, 1, np.where(score < 0.5, 0, score))
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(latent)
    colors = ["blue" if label == 0 else "red" if label == 1 else "purple" for label in score_bin]
    plt.figure(figsize=(10, 6))
    plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=colors, alpha=0.9, marker="o", s=1)
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="blue", markersize=10, label="Score 0"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="purple", markersize=10, label="Score 0.5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="red", markersize=10, label="Score 1"),
    ]
    plt.title(f"{which_score}, epoch={epoch + 1}")
    plt.xlabel("t-SNE axis 1")
    plt.ylabel("t-SNE axis 2")
    plt.grid(True)
    plt.legend(handles=legend_elements)
    plt.savefig(TSNE_DIR + f"{filename}_{which_score}_epoch{epoch + 1}_{which_score}")


losses = []
for epoch in range(EPOCHS):
    latent_all, score_all, cvae_score_all = [], [], []
    for i, (question, answer1, answer2, score) in enumerate(train_loader):
        model.optimizer.zero_grad()
        score_hat, mu, logvar = model.forward(score, answer1, answer2, question)
        save_latent(mu, score, score_hat, latent_all, score_all, cvae_score_all)
        BCE, KLD = model.loss_function(score_hat, score.to(torch.float32).to(device), mu, logvar)
        loss = BCE + KLD
        losses.append(loss.item())
        writer.add_scalar("Loss/train", loss.item(), epoch * len(train_loader) + i)
        writer.add_scalar("BCE Loss/train", BCE.item(), epoch * len(train_loader) + i)
        writer.add_scalar("KLD Loss/train", KLD.item(), epoch * len(train_loader) + i)
        loss.backward()
        model.optimizer.step()
    if (epoch + 1) % 3 == 0:
        training_set_accuracy = test(model, train_loader, Z_COUNT, LATENT_DIM, fixed_z=True)
        testing_set_accuracy = test(model, test_loader, Z_COUNT, LATENT_DIM, fixed_z=True)
        print(f"====> Training Set Accuracy%: {training_set_accuracy:.2f} %")
        print(f"====> Testing set Accuracy%: {testing_set_accuracy:.2f} %")
    plot_tsne_all(latent_all, score_all, epoch, "True score")
    plot_tsne_all(latent_all, cvae_score_all, epoch, "CVAE score")

torch.save(model.state_dict(), SAVE_DIR + filename + ".pth")

training_set_accuracy = test(model, train_loader, Z_COUNT, LATENT_DIM, fixed_z=True)
testing_set_accuracy = test(model, test_loader, Z_COUNT, LATENT_DIM, fixed_z=True)
print(filename)
print(f"====> Training Set Accuracy%: {training_set_accuracy:.2f} %")
print(f"====> Testing set Accuracy%: {testing_set_accuracy:.2f} %")
