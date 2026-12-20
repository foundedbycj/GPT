import torch
import torch.nn as nn
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
data = pd.read_csv('data.csv')