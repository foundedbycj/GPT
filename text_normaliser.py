import torch.nn as nn
import torch


class TextNormaliser:

    def __init__(self,vocab ):
        self.vocab = vocab

    def tokenise (self,data):
        text = []
        for sentence in data:
            token = sentence.lower().split()
            text.append(token)


        return text

    def encode_text(self,data):
        sentences = []
        
        for sentence in data:
            series = []
            for word in sentence:
                series.append(self.vocab.get(word,self.vocab['<UNK>']))
            sentences.append(torch.tensor(series,dtype=torch.long))



        return sentences

class PositionalEncoding(nn.Module):

    def __init__(self,dim_model,max_len=5000,dropout=0.1):

        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeroes(max_len,dim_model)
        position = torch.arange(0,max_len).unsqueeze(1)
        k  = torch.arange(0,dim_model,2)/dim_model

        div_term = 1/(10000*k)


        pe[:,0::2]= torch.sin(position*div_term)
        pe[:,1::2]= torch.cos(position*div_term)
        pe= pe.unsqueeze(0)
        self.register_buffer("pe",pe)

    def forward(self,x):
        x= x + self.pe[:,:x.size(1),:]
        return self.dropout(x)