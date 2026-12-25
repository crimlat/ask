import torch
from torch import nn
import torch.nn.functional as F
class Block(nn.Module):
 def __init__(self,d):
  super().__init__();self.d=d;self.temporal=nn.Conv1d(12,12,3,dilation=d);self.q=nn.Linear(12,4,bias=False);self.k=nn.Linear(12,4,bias=False)
  self.low=nn.Linear(12,12);self.high=nn.Linear(12,12);self.gate=nn.Linear(16,12);self.drop=nn.Dropout(.25)
 def forward(self,h,e):
  b,t,n,c=h.shape;z=h.permute(0,2,3,1).reshape(b*n,c,t)
  z=F.gelu(self.temporal(F.pad(z,(2*self.d,0)))).reshape(b,n,c,t).permute(0,3,1,2)
  z=h+self.drop(z);a=(F.relu(e@e.T)[None,None]+torch.einsum('btnd,btmd->btnm',self.q(z),self.k(z))/2).softmax(-1)
  az=torch.einsum('btnm,btmh->btnh',a,z);ee=e[None,None].expand(b,t,-1,-1)
  g=self.gate(torch.cat([z,ee],-1)).sigmoid();message=g*self.low(az)+(1-g)*self.high(z-az)
  return z+self.drop(F.gelu(message))

class Model(nn.Module):
 def __init__(self,name,n=7):
  super().__init__();self.emb=nn.Parameter(torch.randn(n,4)*.1);self.change=nn.Linear(6,1);self.input=nn.Linear(2,12);self.node=nn.Linear(4,12)
  self.blocks=nn.ModuleList([Block(d) for d in [1,2,4,1]]);self.drop=nn.Dropout(.25);self.head=nn.Linear(17*n*12,1)
 def encode(self,x):
  b,n,t=x.shape;level=x.transpose(1,2).unsqueeze(-1);prev=F.pad(x[:,:,:-1],(1,0)).transpose(1,2).unsqueeze(-1)
  delta=level-prev;delta=delta.clone();delta[:,0]=0;e=self.emb[None,None].expand(b,t,-1,-1)
  g=self.change(torch.cat([level,delta,e],-1)).sigmoid();h=F.gelu(self.input(torch.cat([level,g*delta],-1))+self.node(e))
  for block in self.blocks:h=block(h,self.emb)
  return h
 def forward(self,x):return self.head(self.drop(self.encode(x)).flatten(1)).squeeze(-1)
