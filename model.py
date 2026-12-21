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

    def __init__(self,dim_model):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(dim_model,dim_model),
            nn.ReLU(),
            nn.Linear(dim_model,dim_model)
        )

    def forward (self,x):

        return self.layer(x)


class MultiHeadAttn(nn.Module):
    def __init__(self,dim_model,num_head,dropout=0.1,padding_mask=None,causal_mask=None):
        super().__init__()

        self.dim_head = dim_model//num_head

        self.layers = nn.ModuleList(
            [SelfAttn(self.dim_head,dim_model,dropout)
            for _ in num_head]

        )


    def forward(self,x):

        for layer in self.layers:
            output = layer(x)

