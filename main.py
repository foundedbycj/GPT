import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence

data  = pd.read_json("hf://datasets/tinyopsec/Tsundere-RP-5K/Tsundere-RP-5K.jsonl", lines=True)

print(data.shape)

vocab = {
 
    'PAD':0,
    'UNK':1,
    "SOS":2,
    "END":3


}

