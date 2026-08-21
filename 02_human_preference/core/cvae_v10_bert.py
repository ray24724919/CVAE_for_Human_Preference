import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from transformers import BertTokenizer, BertModel
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv('../data/dataset.csv')
questions = df['question'].tolist()
answer_0 = df['answer_0'].tolist()
answer_1 = df['answer_1'].tolist()
scores = df['score_0'].tolist()

class QADataSet(Dataset):
    def __init__(self, questions, answers_0, answers_1, scores):
        self.questions = np.r_[questions, questions]
        self.answers_0 = np.r_[answers_0, answers_1]
        self.answers_1 = np.r_[answers_1, answers_0]
        self.scores = np.r_[self.score_rerange(self.scale_to_01(np.array(scores))),
                            np.array([1 - i for i in self.score_rerange(self.scale_to_01(np.array(scores)))])].astype(np.float32)
    
    def scale_to_01(self, x):
        return (x + 1) / 2
 
    def score_rerange(self, score):
        return np.where(score > 0.5, 1, 0)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        question = self.questions[idx]
        answer_0 = self.answers_0[idx]
        answer_1 = self.answers_1[idx]
        score = self.scores[idx]
        return question, answer_0, answer_1, score

class BertCVAE(nn.Module):
    def __init__(self, bert_model_name, input_dim, encoder_hidden_dim, decoder_hidden_dim, latent_dim, var_clip):
        super(BertCVAE, self).__init__()
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.input_dim = input_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.decoder_hidden_dim = decoder_hidden_dim
        self.latent_dim = latent_dim
        self.var_clip = var_clip

        # Encoder layers
        self.encoder1 = nn.Linear(self.input_dim + 768 * 3, self.encoder_hidden_dim[0])  # Concatenate embeddings from q, a0, and a1
        self.encoder2 = nn.Linear(self.encoder_hidden_dim[0], self.encoder_hidden_dim[1])
        self.encoder3 = nn.Linear(self.encoder_hidden_dim[1], self.encoder_hidden_dim[2])
        self.encoder4 = nn.Linear(self.encoder_hidden_dim[2], self.encoder_hidden_dim[3])
        self.encoder5 = nn.Linear(self.encoder_hidden_dim[3], self.encoder_hidden_dim[4])
        self.fc_mu = nn.Linear(self.encoder_hidden_dim[4], self.latent_dim)
        self.fc_logvar = nn.Linear(self.encoder_hidden_dim[4], self.latent_dim)

        # Decoder layers
        self.decoder1 = nn.Linear(self.latent_dim + 768 * 3, self.decoder_hidden_dim[0])  # Concatenate z and condition
        self.decoder2 = nn.Linear(self.decoder_hidden_dim[0], self.decoder_hidden_dim[1])
        self.decoder3 = nn.Linear(self.decoder_hidden_dim[1], self.decoder_hidden_dim[2])
        self.decoder4 = nn.Linear(self.decoder_hidden_dim[2], self.decoder_hidden_dim[3])
        self.decoder5 = nn.Linear(self.decoder_hidden_dim[3], input_dim)

        self.optimizer = torch.optim.Adam(params=self.parameters(), lr=1e-3)

    def encode(self, score, condition):
        x = torch.cat([score, condition], dim=1).to(device).to(torch.float32)
        h = F.relu(self.encoder1(x))
        h = F.relu(self.encoder2(h))
        h = F.relu(self.encoder3(h))
        h = F.relu(self.encoder4(h))
        h = F.relu(self.encoder5(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        logvar = torch.clamp(logvar, min=-self.var_clip, max=self.var_clip)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, condition):
        x = torch.cat([z, condition], dim=1).to(device).to(torch.float32)
        h = F.relu(self.decoder1(x))
        h = F.relu(self.decoder2(h))
        h = F.relu(self.decoder3(h))
        h = F.relu(self.decoder4(h))
        score_hat = torch.sigmoid(self.decoder5(h))
        return score_hat

    def get_condition(self, question, answer_0, answer_1):
        question_enc = self.tokenizer(question, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        answer_0_enc = self.tokenizer(answer_0, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        answer_1_enc = self.tokenizer(answer_1, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)

        # Get embeddings from BERT
        with torch.no_grad():
            question_emb = self.bert(**question_enc).last_hidden_state.mean(dim=1)
            answer_0_emb = self.bert(**answer_0_enc).last_hidden_state.mean(dim=1)
            answer_1_emb = self.bert(**answer_1_enc).last_hidden_state.mean(dim=1)

        # Concatenate the embeddings to form the condition
        condition = torch.cat([question_emb, answer_0_emb, answer_1_emb], dim=1)  # (batch_size, hidden_size*3)
        return condition

    def forward(self, score, question, answer_0, answer_1):
        condition = self.get_condition(question, answer_0, answer_1)
        mu, logvar = self.encode(score, condition)
        z = self.reparameterize(mu, logvar)
        score_hat = self.decode(z, condition)
        return score_hat, mu, logvar
    
    def loss_function(self, score_hat, score, mu, logvar):
        BCE = F.mse_loss(score, score_hat)
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return BCE, KLD

def train(model, train_loader, test_loader, epochs, writer):
    losses = []
    for epoch in tqdm.tqdm(range(epochs)):
        epoch_loss = 0
        for i, (question, answer_0, answer_1, score) in (enumerate(train_loader)):
            model.optimizer.zero_grad()
            score = score.to(device).unsqueeze(1)
            score_hat, mu, logvar = model.forward(score, question, answer_0, answer_1)
            BCE, KLD = model.loss_function(score_hat, score, mu, logvar)
            loss = BCE + KLD
            loss.backward()
            model.optimizer.step()
            epoch_loss += loss.item()
            writer.add_scalar('Loss/train', loss.item(), epoch * len(train_loader) + i)
            writer.add_scalar('BCE Loss/train', BCE.item(), epoch * len(train_loader) + i)
            writer.add_scalar('KLD Loss/train', KLD.item(), epoch * len(train_loader) + i)
        losses.append(epoch_loss / len(train_loader))
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss / len(train_loader)}")
        # if (epoch + 1) % 4 == 0:
        #     print('...testing...')
        #     testing_set_accuracy = test(model, test_loader)
        #     print('====> Testing set Accuracy%: {:.2f} %'.format(testing_set_accuracy))
        if (epoch + 1) % 10 == 0:
            print('...testing...')
            training_set_accuracy = test(model, train_loader)
            print('====> Training Set Accuracy%: {:.2f} %'.format(training_set_accuracy))  
    return losses

def test(model, dataloader):
    true_predict = 0
    no_use_predict = 0
    total_round = 0
    z = torch.randn(z_count, latent_dim).to(torch.float32).to(device)
    for _, (question, answer_0, answer_1, score) in enumerate(dataloader):
        score_hat = []
        for i in range(len(question)):
            total_round += 1
            condition = model.get_condition(question[i], answer_0[i], answer_1[i]).to(device).to(torch.float32)
            c = torch.tile(condition, (z_count,1))
            score_hat.append(torch.mean(model.decode(z, c)).item())
            if (score[i] > 0.5 and score_hat[i] > 0.5) or (score[i] < 0.5 and score_hat[i] < 0.5):
                true_predict += 1
            elif (score[i] == 0.5):
                no_use_predict += 1
    accuracy = true_predict/(total_round - no_use_predict) * 100
    return accuracy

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

if __name__ == "__main__":

    batch_size = 32
    test_split = 0.2
    random_seed = 42
    epochs = 150
    encoder_hidden_dim = [1024, 512, 256, 128, 64]
    decoder_hidden_dim = [1024, 512, 128, 16]
    latent_dim = 128
    z_count = 100
    var_clip = 1000
    input_dim = 1
    bert_model_name = 'bert-base-uncased'

    tokenizer = BertTokenizer.from_pretrained(bert_model_name)
    dataset = QADataSet(questions, answer_0, answer_1, scores)
    filename = 'epochs_{}_batch_size_{}_latent_dim_{}'.format(
    epochs, batch_size, latent_dim)
    train_loader, test_loader = split_data(dataset, batch_size, test_split, shuffle_dataset=True, random_seed=random_seed)

    model = BertCVAE(bert_model_name, input_dim, encoder_hidden_dim, decoder_hidden_dim, latent_dim, var_clip).to(device)
    writer = SummaryWriter("./record_10/" + str(filename))

    train(model, train_loader, test_loader, epochs=epochs, writer=writer)
    torch.save(model.state_dict(),'../results/models/v10/'+ str(filename) + '.pth')

    training_set_accuracy = test(model, train_loader)
    testing_set_accuracy = test(model, test_loader)
    print(str(filename))
    print('...final result testing...')
    print('====> Training Set Accuracy%: {:.2f} %'.format(training_set_accuracy))
    print('====> Testing set Accuracy%: {:.2f} %'.format(testing_set_accuracy))
