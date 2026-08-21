from __future__ import print_function
import argparse
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from sklearn.preprocessing import LabelBinarizer
import numpy as np
from torch.autograd import Variable
import matplotlib.pyplot as plt

project_root = '/Users/raychen/Documents/CVAE/CVAE_imp'
os.chdir(project_root)

no_cuda = False
cuda_available = not no_cuda and torch.cuda.is_available()

BATCH_SIZE = 64
EPOCH = 100
SEED = 42
A = []

torch.manual_seed(SEED)

device = torch.device("cuda" if cuda_available else "cpu")

kwargs = {'num_workers': 1, 'pin_memory': True} if cuda_available else {}

###
train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./MNIST_data', train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=BATCH_SIZE, shuffle=True, **kwargs)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./MNIST_data', train=False, transform=transforms.ToTensor()),
    batch_size=BATCH_SIZE, shuffle=True, **kwargs)

#print(train_loader.dataset.train_labels)
print(test_loader.dataset.test_labels)

class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()
        
        self.fc1 = nn.Linear(794, 400) ##Fully Connected Layer
        self.fc21 = nn.Linear(400, 20)
        self.fc22 = nn.Linear(400, 20)  
        self.fc3 = nn.Linear(30, 400)
        self.fc4 = nn.Linear(400, 794)
        
        self.lb = LabelBinarizer()  ##LabelBinarizer 對象，通常用於將label轉換為二進制的conditional info.，以供 CVAE 使用。

    ##將 label 進行 one-hot coding
    def to_Categorical(self, y: torch.FloatTensor):
        y_n = y.numpy() ##change tensor to numpy array because LabelBinarizer usually us numpy array to input
        self.lb.fit(list(range(0,10))) ##label 0~9
        y_one_hot = self.lb.transform(y_n)
        floatTensor = torch.FloatTensor(y_one_hot)
        return floatTensor
        
    def encode(self, x, y):
        y_c = self.to_Categorical(y)
        ##input sample and label y 的 one-hot vector connection
        con = torch.cat((x, y_c), 1)
        h1 = F.relu(self.fc1(con))
        return self.fc21(h1), self.fc22(h1)  ##means and variances

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5*logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)   ##z = µ(X) + Σ ^1/2(X) ∗ eps.
        else:
            return mu
        
    def decode(self, z, y):
        y_c = self.to_Categorical(y)
        cat = torch.cat((z, y_c), 1)
        h3 = F.relu(self.fc3(cat))
        return F.sigmoid(self.fc4(h3))

    def forward(self, x, y):
        mu, logvar = self.encode(x.view(-1, 784), y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar
    
    def sample(self, c):
        mu = torch.zeros(c.size()[0],20)
        logvar = torch.zeros(c.size()[0],20)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, c), mu, logvar


## Reconstruction + KL divergence losses summed over all elements and batch
def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) ## 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)

    return BCE + KLD

model = CVAE().to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)

def train(epoch):
    #Sets the module in training mode.
    model.train()
    train_loss = 0
    index = 0
    for batch_idx, (data, label) in enumerate(train_loader):
        data = data.to(device) #[64, 1, 28, 28]
        
        optimizer.zero_grad()
        
        recon_batch, mu, logvar = model(data, label)
        flat_data = data.view(-1, data.shape[2]*data.shape[3])
        y_condition = model.to_Categorical(label)
        con = torch.cat((flat_data, y_condition), 1)
        
        loss = loss_function(recon_batch, con, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

        if batch_idx % 10 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch,
                batch_idx * len(data),
                len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item() / len(data)))
        index = index + 1
        if index % 100 == 0:
            torch.save(model.state_dict(),'./model/'+str(index))
    print('====> Epoch: {} Average loss: {:.4f}'.format(
          epoch, train_loss / len(train_loader.dataset)))
    A.append(train_loss / len(train_loader.dataset))
    
index, (data, label) = enumerate(train_loader).__next__()
print(index, data.shape, label.shape)

def test(epoch):
    #Sets the module in evaluation mode
    model.eval()
    test_loss = 0

    with torch.no_grad():
        for i, (data, label) in enumerate(test_loader):
            data = data.to(device)
            recon_batch, mu, logvar = model.sample(label)
            
            flat_data = data.view(-1, data.shape[2]*data.shape[3])
            
            y_condition = model.to_Categorical(label)
            con = torch.cat((flat_data, y_condition), 1)
            test_loss += loss_function(recon_batch, con, mu, logvar).item()

            if i == 0:
                n = min(data.size(0), 8)
                recon_image = recon_batch[:, 0:recon_batch.shape[1]-10]
                print(recon_image.shape)
                recon_image = recon_image.view(BATCH_SIZE, 1, 28,28)
                print('---',recon_image.shape)
                comparison = torch.cat([data[:n],
                                      recon_image.view(BATCH_SIZE, 1, 28, 28)[:n]])
                #output_dir = os.path.join('result', 'reconstruction')
                #file_path = os.path.join(output_dir, 'reconstruction_' + str(epoch) + '.png')
                #save_image(comparison.cpu(), file_path, nrow=n)

                save_image(comparison.cpu(),'results/reconstruction/reconstruction_' + 'Epoch_' + str(epoch) + '.png', nrow=n)

    test_loss /= len(test_loader.dataset)
    print('====> Test set loss: {:.4f}'.format(test_loss))


for epoch in range(1, EPOCH + 1):
    train(epoch)
    test(epoch)
    with torch.no_grad():

        sample = torch.randn(64, 20).to(device)
      
        c = np.zeros(shape=(sample.shape[0],))
        rand = np.random.randint(0, 10)
        print(f"Random number: {rand}")
        c[:] = rand
        c = torch.FloatTensor(c)
        sample = model.decode(sample, c).cpu() 
        generated_image = sample[:, 0:sample.shape[1]-10]  ##模型的輸出矩陣：每一行的末尾都加了one-hot向量，要去掉這個one-hot向量再轉換為圖片。
        
        #output_dir = os.path.join('result/sample')
        #file_path = os.path.join(output_dir, 'sample_' + str(epoch) + '.png')
        #FileName = 'sample_' + str(epoch) + '.png'
        save_image(generated_image.view(64, 1, 28, 28), 'results/sample/sample_' + 'Epoch_' +str(epoch) + '_' + 'num_' + str(rand) + '.png')

plt.plot(A)
plt.xlabel('Epoch')
plt.ylabel('AVG. LOSS')
plt.grid(True)
plt.savefig('train_curve/'+ 'BATCH_SIZE_' + str(BATCH_SIZE) +'EPOCH_'+ str(EPOCH) +'SEED_'+ str(SEED))
#plt.show()