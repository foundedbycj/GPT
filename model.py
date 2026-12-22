import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence


class SelfAttn(nn.Module):
    
    def __init__(self,dim_model,out_dim,dropout=0.1,padding_mask=None,causal_mask=None):

        super().__init__()

        self.padding_mask = padding_mask
        self.causal_mask  = causal_mask

        self.wQ = nn.Linear(dim_model,dim_model)
        self.wK = nn.Linear(dim_model,dim_model)
        self.wV = nn.Linear(dim_model,dim_model)

        self.wO = nn.Linear(dim_model,dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):

        Q = self.wQ(x)
        K = self.wK(x)
        V = self.wV(x)

        score  = Q@torch.transpose(K,-1,0)
        score  = score/K.shape(-1)
        
        if self.valid_mask is not None:
            
            score = score.masked_fill(
                ~self.valid_mask.unsqueeze(1),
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
    def __init__(self,dim_model,num_head,dropout=0.1,padding_mask=None,causal_mask=None):
        super().__init__()

        self.dim_head = dim_model//num_head

        self.layers = nn.ModuleList(
            [SelfAttn(self.dim_head,dim_model,dropout)
            for _ in range(num_head)]

        )

        self.wO = nn.Linear(dim_model,dim_model)


    def forward(self,x):

        output = []
        for layer in self.layers:
            score = layer(x)
            output.append(score)

        output = torch.cat(tensors=output,dim=-1)
        return self.wO(output)


class EncoderBlock(nn.Module):
    def __init__(self,dim_model,d_ff,num_head,dropout=0.1,padding_mask=None,causal_mask=None):
        super().__init__()

        self.attn = MultiHeadAttn(dim_model,num_head,dropout,padding_mask,causal_mask)
        self.linear = Dense(dim_model,d_ff)
        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)

    def forward(self,x):
        x = self.attn(x)+x
        x = self.norm1(x)
        x = self.linear(x)+x
        x = self.norm2(x)

        return x


class Encoder(nn.Module)



