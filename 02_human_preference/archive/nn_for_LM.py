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
import os


device = torch.device("cuda")
if not os.path.exists('plot_nn'):
    os.makedirs('plot_nn')
if not os.path.exists('record_nn'):
    os.makedirs('record_nn')
if not os.path.exists('models_nn'):
    os.makedirs('models_nn')
if not os.path.exists('plot_acc_curve'):
    os.makedirs('plot_acc_curve')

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

#NeuralNetwork class
class NeuralNetwork(nn.Module):
    def __init__(self, score_dim, input_dim, hidden_dim):
        super(NeuralNetwork, self).__init__()
        self.input_dim = input_dim
        self.output_dim = score_dim
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, hidden_dim)
        self.layer4 = nn.Linear(hidden_dim, score_dim)

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)


    def forward(self, y1, y2, x):
        condition = torch.cat([y1, y2, x], dim = 1).to(device).to(torch.float32)
        start = F.relu(self.layer1(condition))
        start = F.relu(self.layer2(start))
        start = F.relu(self.layer3(start))
        score_hat = F.sigmoid(self.layer4(start))
        return score_hat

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
    model.train()
    training_acc =[]
    testing_acc = []
    losses = []
    for epoch in tqdm.tqdm(range(epochs)):
        for i, (question, answer1, answer2, score) in enumerate(dataloader):
            model.optimizer.zero_grad()
            score_hat = model.forward(answer1, answer2, question)
            loss = F.mse_loss(torch.from_numpy(np.array(score)).to(torch.float32).to(device), score_hat)
            losses.append(loss.item())
            writer.add_scalar('Loss/train', loss.item(), epoch*len(dataloader)+i)
            loss.backward()
            model.optimizer.step()
        if epoch % 5==0:
            training_acc.append(test(model, train_loader))
            testing_acc.append(test(model, test_loader))
    plot_acc_curve(training_acc, testing_acc)
    return losses

#testing
def test(model, dataloader):
    model.eval()
    true_predict = 0
    no_use_predict = 0
    total_round = 0
    score_hat = []
    for _, (question, answer1, answer2, score) in enumerate(dataloader):
        preds = model.forward(answer1, answer2, question)
        score_hat.extend(preds.cpu().detach().numpy())
        for i in range(len(score)):
            # p = np.random.randint(100000, size=1)
            # if (dataloader==test_loader) and (p==0):
            #     print('True score:' + str(score[i].item()) + ' Predict score:' + str(preds[i].item()))
            total_round += 1
            if (score[i] > 0.5 and preds[i] > 0.5) or (score[i] < 0.5 and preds[i] < 0.5):
                true_predict += 1
            elif (score[i] == 0.5):
                no_use_predict += 1
    accuracy = true_predict/(total_round - no_use_predict) * 100
    # print('meaningful data count:' + str(total_round - no_use_predict))
    return accuracy

#plot function
def plot_learning_curve(losses, filename, epochs):
    plt.figure(2)
    plt.plot(np.arange(len(losses)), losses)
    plt.ylabel('Loss')
    plt.title('epochs = {}'.format(int(epochs)))
    plt.grid(True)
    plt.savefig('./plot_nn/'+str(filename))

def plot_acc_curve(training_acc, testing_acc):
    plt.figure(1)
    plt.plot(np.arange(len(training_acc))*20, training_acc, label='training_acc')
    plt.plot(np.arange(len(testing_acc))*20, testing_acc, label='testing_acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('./plot_acc_curve/'+str(filename)+'_acc')

    

    

#hyperparameters
epochs = 120
batch_size = 1
hidden_dim = 2048
random_seed = 420
test_split = 0.1

filename = 'epochs_{}_batch_size_{}_hidden_dim_{}'.format(
    epochs, batch_size, hidden_dim)
writer = SummaryWriter("./record_nn/"+ str(filename))

score_dim = len(data_preprocess().score[0]) #1
input_dim = 3*len(data_preprocess().question[0]) #384*3

model = NeuralNetwork(score_dim, input_dim, hidden_dim).to(device)

#dataloder
train_loader, test_loader = split_data(dataset=data_preprocess(), batch_size=batch_size, test_split=test_split, 
                                        shuffle_dataset=True, random_seed=random_seed)
all_dataloader = DataLoader(dataset=data_preprocess(), batch_size=batch_size, shuffle=True)

#training and save dict
losses = train(model, train_loader, epochs=epochs)
plot_learning_curve(losses, filename, epochs)
torch.save(model.state_dict(),'./models_nn/'+ str(filename) + '.pth')

#testing accuracy
training_set_accuracy = test(model, train_loader)
testing_set_accuracy = test(model, test_loader)
print(str(filename))
print('====> Training Set Accuracy%: {:.2f} %'.format(training_set_accuracy))
print('====> Testing set Accuracy%: {:.2f} %'.format(testing_set_accuracy))