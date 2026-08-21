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


BATCH_SIZE = 64
EPOCH = 100
SEED = 8
K = 10

#torch.cuda.init
#no_cuda = False
#cuda_available = not no_cuda and torch.cuda.is_available()

torch.manual_seed(SEED)

#device = torch.device("cuda" if cuda_available else "cpu")

if torch.cuda.is_available():
  print(True)
else:
  print(False)


theta = np.array([0.3, -0.5, 0.2, -0.7,-0.1])
contextMus = np.zeros(len(theta))
contextSigma = np.eye(len(theta)) * 10
#print(contextMus)
#print(contextSigma)

c = torch.eye(K)
print(c)
#with torch.no_grad():
 #       for i, (data, label) in enumerate(test_loader):
  #          data = data.to(device)
   #         print(len(data))