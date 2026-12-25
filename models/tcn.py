"""Causal dilated residual TCN; final classification reads the whole trial."""
import torch
from torch import nn
import torch.nn.functional as F

class CausalConv(nn.Module):
    def __init__(self,channels,dilation):
        super().__init__()
        self.left=2*dilation
        self.conv=nn.Conv1d(channels,channels,3,dilation=dilation,padding=0)
    def forward(self,x):return self.conv(F.pad(x,(self.left,0)))

class Block(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.body=nn.Sequential(CausalConv(20,dilation),nn.GELU(),nn.Dropout(.25),CausalConv(20,dilation),nn.GELU())
    def forward(self,x):return x+self.body(x)

class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv1d(7,20,1),nn.GELU(),Block(1),Block(2),Block(4))
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(20*17,1))
    def forward(self,x):return self.head(self.encoder(x)).squeeze(-1)
