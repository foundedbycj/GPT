import model
import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from text_normaliser import TextNormaliser,PositionalEncoding
data = pd.read_csv('data.csv')



data = data['english'].dropna(axis=0)


X = data.iloc[:,:-1]
y = data.iloc[:,1:]

vocab = {
 
    '<PAD>':0,
    '<UNK>':1,
    "<SOS>":2,
    "<END>":3


} 

            
normaliser = TextNormaliser(vocab)

X  = normaliser.tokenise(X) 
y  = normaliser.tokenise(y)
for sentence in X :
    for word in sentence : 
        if word not in vocab :
            vocab[word] = len(vocab)

for sentence in y :
    for word in sentence: 
        if word not in vocab:
            vocab[word] = len(vocab)


X  = pad_sequence(normaliser.encode_text(X),batch_first=True,padding_value=vocab["<PAD>"])
y  = pad_sequence(normaliser.encode_text(y),batch_first=True,padding_value=vocab["<PAD>"])

print(X)
