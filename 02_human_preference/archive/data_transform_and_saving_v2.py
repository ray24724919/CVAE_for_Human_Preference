from datasets import load_dataset
from transformers import T5Tokenizer
import torch
import torch.utils.data
import numpy as np
import tqdm
from sentence_transformers import SentenceTransformer

dataset = load_dataset("openai/webgpt_comparisons")

model = SentenceTransformer("all-MiniLM-L6-v2")
# tokenizer = T5Tokenizer.from_pretrained('t5-base')

data_size = len(dataset['train']['question']) #19578
x = []
y1_y2 = []
score = []
pad_token = 0

def seq_padding(seqs, pad_token):
    pad_length = max([len(seq) for seq in seqs])
    padded = [seq + ([pad_token] * (pad_length - len(seq))) for seq in seqs]
    return padded ,pad_length

for i in tqdm.tqdm(range(data_size)):
    x.append(model.encode(dataset['train']['question'][i]['full_text'])) #, return_tensors="pt".squeeze(0)
    y1_y2.append(model.encode(dataset['train']['answer_0'][i]))
    y1_y2.append(model.encode(dataset['train']['answer_1'][i]))
    score.append(dataset['train']['score_0'][i])

x, x_length = seq_padding(x,pad_token)
y1_y2, y1_y2_length = seq_padding(y1_y2, pad_token)
length = np.zeros(2)
length[0] = x_length
length[1] = y1_y2_length

x, y1_y2, score = np.array(x),np.array(y1_y2), np.array(score)

np.savetxt('x_new.csv', x)
np.savetxt('y1_y2_new.csv', y1_y2)
np.savetxt('score_new.csv',score)
np.savetxt('length_new.csv', length)
