import numpy as np
from matplotlib import pyplot as plt
import pickle
import glob
import seaborn as sns

numExps = 20
test = [200,400,600,800,1000]

# path = "./z_cdf/episode_0/"
# cdfs = []

# for file in glob.glob(path + "*.pkl"):
#     with open(file, 'rb') as f:
#         cdf = pickle.loads(f.read())
#         cdfs.append(cdf)

# cdfs = np.array(cdfs)

# print(cdfs.shape)  #(5,100000,2)

# plt.figure(1)
# sns.histplot(cdfs[0][:][:])
# plt.show()
# plt.figure(2)
# sns.histplot(cdfs[1])
# plt.show()

all_data = []

for i in range(numExps):
    datas = []
    for j in test:
        f = open(r'./z_cdf/episode_' + str(i) + '_t_'+ str(j) + 't' + '.pkl','rb')
        info = pickle.load(f)
        data = np.array(info)
        datas.append(data)
    datas = np.array(datas)
    all_data.append(datas)
all_data = np.array(all_data)

print(all_data.shape) # (20,5,100000,2)

mean_all = np.mean(all_data, axis = 0)

print(mean_all.shape) # (5,100000,2)
mean_all_0 = []
mean_all_1 = []

for i in range(len(mean_all)):
    data = []
    for j in mean_all[i]:
        data.append(j[0])
    mean_all_0.append(data)

mean_all_0 = np.array(mean_all_0)
print(mean_all_0.shape) # (5, 100000)

for i in range(len(mean_all)):
    data = []
    for j in mean_all[i]:
        data.append(j[1])
    mean_all_1.append(data)

mean_all_1 = np.array(mean_all_1)

# print(mean_all[0].shape)
plt.figure(1, figsize=(10, 8))

for i in range(len(test)):
    plt.subplot(2, 3, i+1)
    sns.histplot(mean_all_0[i])
    plt.grid(True)
    plt.title('t = ' + str(test[i]))
    # plt.plot(mean_all[i][:][0], label = str(test[i]))
# plt.title('Dimension 0')
plt.show()

plt.figure(2, figsize=(10, 8))

for i in range(len(test)):
    plt.subplot(2, 3, i+1)
    sns.histplot(mean_all_1[i])
    plt.grid(True)
    plt.title('t = ' + str(test[i]))
    # plt.plot(mean_all[i][:][0], label = str(test[i]))
# plt.title('Dimension 1')
plt.show()