from text_normaliser import PositionalEncoding
from torch import dropout
from numpy import diag
import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence


class SelfAttn(nn.Module):
    
    def __init__(self,dim_model,out_dim,dropout=0.1):

        super().__init__()

        

        self.wQ = nn.Linear(dim_model,dim_model)
        self.wK = nn.Linear(dim_model,dim_model)
        self.wV = nn.Linear(dim_model,dim_model)

        self.wO = nn.Linear(dim_model,dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,padding_mask=None,causal_mask=None):

        Q = self.wQ(x)
        K = self.wK(x)
        V = self.wV(x)

        score  = Q@torch.transpose(K,-1,0)
        score  = score/K.shape(-1)
        
        if self.valid_mask is not None:
            
            score = score.masked_fill(
                ~padding_mask.unsqueeze(1),
                torch.float('-inf')
            
            )

        if self.causal_mask is not None:

            score = score.masked_fill(
                causal_mask,
                torch.float('-inf')
            )

        output = torch.softmax(score,dim=-1)@V

        return self.dropout(output)

class Dense(nn.Module):

    def __init__(self,dim_model,dff):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(dim_model,dff),
            nn.ReLU(),
            nn.Linear(dff,dim_model)
        )

    def forward (self,x):

        return self.layer(x)


class MultiHeadAttn(nn.Module):
    def __init__(self,dim_model,num_head,dropout=0.1):
        super().__init__()

        self.dim_head = dim_model//num_head

        self.layers = nn.ModuleList(
            [SelfAttn(self.dim_head,dim_model,dropout)
            for _ in range(num_head)]

        )

        self.wO = nn.Linear(dim_model,dim_model)
        self.dropout = nn.Dropout(p=dropout)


    def forward(self,x,valid_mask,causal_mask=None):

        output = []
        for layer in self.layers:
            score = layer(x)
            output.append(score)

        output = torch.cat(tensors=output,dim=-1)
        return self.dropout(self.wO(output))




class DecoderBlock(nn.Module):
    def __init__(self,dim_model,d_ff,num_head,dropout=0.1):
        super().__init__()
        causal_mask = torch.triu(torch.ones())

        self.attn = MultiHeadAttn(dim_model,num_head,dropout)
        self.linear = Dense(dim_model,d_ff)
        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)

    def forward(self,x,valid_mask):

        seq_len = x.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len,seq_len),diagonal=1).bool()
        x = self.attn(x,valid_mask,causal_mask)+x
        x = self.norm1(x)
        x = self.linear(x)+x
        x = self.norm2(x)

        return x


class Decoder(nn.Module):

    def __init__(self,dim_model,d_ff,num_head,num_layer=12):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderBlock(dim_model,d_ff,num_head,dropout=0.1)
            
            for _ in range (num_layer)
        ])

        self.linear = nn.Sequential(
            nn.Linear(in_features=dim_model,out_features=d_ff),
            nn.ReLU(),
            nn.Linear(d_ff,dim_model))

        self.positonal_encoding = PositionalEncoding(dim_model=dim_model)

        
    def forward(self,x,valid_mask,causal_mask):
        x = self.positonal_encoding(x)

        x = self.layers(x,valid_mask)
        x = self.linear(x)


        return x



