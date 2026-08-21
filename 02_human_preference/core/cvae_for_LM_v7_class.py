import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from cvae_model import CVAEShallow, ScoreDataset, split_data, train, test, plot_learning_curve, device

epochs = 21
batch_size = 20
hidden_dim = 250
latent_dim = 2
var_clip = 1000
z_count = 100

filename = f"epochs_{epochs}_batch_size_{batch_size}_hidden_dim_{hidden_dim}_latent_dim_{latent_dim}"
writer = SummaryWriter("./record/" + filename)

dataset = ScoreDataset()
input_dim = len(dataset.score[0])
condition_dim = 3 * len(dataset.question[0])

model = CVAEShallow(input_dim, condition_dim, hidden_dim, latent_dim, z_count, var_clip).to(device)

train_loader, test_loader = split_data(dataset, batch_size, test_split=0.2)
losses = train(model, train_loader, epochs, writer=writer)
plot_learning_curve(losses, f"../results/plots/v7/{filename}", epochs)
torch.save(model.state_dict(), f"../results/models/v7/{filename}.pth")

training_set_accuracy = test(model, train_loader, z_count, latent_dim)
testing_set_accuracy = test(model, test_loader, z_count, latent_dim)
print(filename)
print(f"====> Training Set Accuracy%: {training_set_accuracy:.2f} %")
print(f"====> Testing set Accuracy%: {testing_set_accuracy:.2f} %")
