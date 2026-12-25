import torch
from torch import nn
import torch.nn.functional as F
class ResidualConv(nn.Module):
    def __init__(self,width=20):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(width,width,3,padding=1),nn.GELU(),nn.Dropout(.25),nn.Conv1d(width,width,3,padding=1),nn.GELU())
    def forward(self,x):return x+self.body(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(7,20,1),nn.GELU(),ResidualConv(),ResidualConv(),ResidualConv())
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(20*17,1))
    def forward(self,x):return self.head(self.body(x)).squeeze(-1)
