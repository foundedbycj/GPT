import model
import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset

data = pd.read_csv('data.csv')
data = data.drop('hindi',axis=1)

print(data.shape)

vocab = {
 
    'PAD':0,
    'UNK':1,
    "SOS":2,
    "END":3


}


model = model.Decoder(dim_model=)