import numpy as np
import torch as t
def low(h):
 k=np.sinc(2*h*np.arange(-220,221)/1000)*np.hamming(441)
 return k/k.sum()

def exact(x):
 sd=x.std(ddof=1);z=(x-x.mean())/sd
 s=np.diff(np.quantile(z,[.25,.75]))[0]/1.34
 h=1.2*min(1,s if s>0 else 1)*200**(-.2)
 grid=np.linspace(z.min()-6*h,z.max()+6*h,1024)
 d=np.exp(-.5*((grid[:,None]-z)/h)**2).mean(1)/(h*np.sqrt(2*np.pi))
 return np.log(sd)-np.trapezoid(d*np.log(d),grid)

def entropy(x):
 sd,m=t.std_mean(x,dim=1,keepdim=True)
 z=(x-m)/sd
 u=z.sort(1).values
 s=(.25*(u[:,150:151]-u[:,49:50])+.75*(u[:,149:150]-u[:,50:51]))/1.34
 h=t.where(s>0,s.clamp_max(1),1.)*(1.2*200**(-.2))
 step=(u[:,-1:]-u[:,:1]+12*h)/1023
 pos=(z-u[:,:1]+6*h)/step
 j=pos.long();v=pos-j
 hist=x.new_zeros((len(x),1024))
 for i in range(-2,4):
  a=1.
  for l in range(-2,4):
   if l!=i:a=a*((v-l)/(i-l))
  hist.scatter_add_(1,j+i,a)
 f=t.fft.rfft(hist)
 f*=t.exp(-.5*((2*np.pi/1024)*t.arange(513,device=x.device,dtype=x.dtype)*h/step)**2)
 d=t.fft.irfft(f).clamp_min_(1e-100)
 d/=200*step
 return (sd.log()-step*(d*d.log()).sum(1,keepdim=True)).flatten()
