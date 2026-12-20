import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence


class SelfAttn(nn.Module):
    
    def __init__(self,dim_model,dropout=0.1):

        super().__init__()

        self.wK
