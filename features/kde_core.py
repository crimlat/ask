"""Gaussian KDE-DE, original-amplitude scale, float64 CUDA."""
import numpy as np
import torch

OPTIONS = dict(bandwidthCoefficient=1.2, iqrDivisor=1.34,
               tailBandwidths=6, minGridPoints=1024,
               gridPointsPerBandwidth=8, maxGridPoints=65536,
               massTolerance=1e-5)


def cpu_reference(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or x.std(ddof=1)<=0:
        return np.nan
    s=x.std(ddof=1)
    z=(x-x.mean())/s
    q=np.quantile(z,[.25,.75],method='linear')
    scale=min(z.std(ddof=1),(q[1]-q[0])/1.34)
    if scale<=0:
        scale=z.std(ddof=1)
    h=1.2*scale*len(x)**(-.2)
    lo,hi=z.min()-6*h,z.max()+6*h
    ng=max(1024,int(np.ceil((hi-lo)/(h/8)))+1)
    grid=np.linspace(lo,hi,ng)
    f=np.exp(-.5*((grid[:,None]-z[None,:])/h)**2).mean(axis=1)/(h*np.sqrt(2*np.pi))
    a=np.zeros_like(f)
    mask=f>0
    a[mask]=f[mask]*np.log(f[mask])
    return -np.trapezoid(a,grid)+np.log(s)


def gpu_entropy(waves, progress=None, batch_size=64):
    n_total,n_samples=waves.shape
    result=np.full(n_total,np.nan)
    bandwidth=np.full(n_total,np.nan)
    for first in range(0,n_total,batch_size):
        a=torch.as_tensor(waves[first:first+batch_size],dtype=torch.float64,device='cuda')
        s=a.std(dim=1,correction=1)
        valid=torch.isfinite(a).all(dim=1)&torch.isfinite(s)&(s>0)
        positions=torch.nonzero(valid,as_tuple=True)[0]
        if positions.numel()==0:
            continue
        a,s=a[valid],s[valid]
        z=(a-a.mean(dim=1,keepdim=True))/s[:,None]
        q=torch.quantile(z,torch.tensor([.25,.75],dtype=torch.float64,device='cuda'),dim=1,interpolation='linear')
        scale=torch.minimum(z.std(dim=1,correction=1),(q[1]-q[0])/1.34)
        scale=torch.where(scale>0,scale,z.std(dim=1,correction=1))
        h=1.2*scale*n_samples**(-.2)
        lo=z.min(dim=1).values-6*h
        hi=z.max(dim=1).values+6*h
        ng_each=torch.ceil((hi-lo)/(h/8))+1
        ok=torch.isfinite(ng_each)&(ng_each<=65536)&(h>0)
        if not bool(ok.all()):
            z,s,h,lo,hi,positions,ng_each=[v[ok] for v in (z,s,h,lo,hi,positions,ng_each)]
        if positions.numel()==0:
            continue
        ng=max(1024,int(ng_each.max().item()))
        grid=lo[:,None]+(hi-lo)[:,None]*torch.linspace(0,1,ng,dtype=torch.float64,device='cuda')[None,:]
        u=(grid[:,:,None]-z[:,None,:])/h[:,None,None]
        u.square_().mul_(-.5).exp_()
        f=u.mean(dim=2)/(h[:,None]*np.sqrt(2*np.pi))
        del u
        mass=torch.trapezoid(f,grid,dim=1)
        a=torch.where(f>0,f*torch.log(f),torch.zeros_like(f))
        entropy=-torch.trapezoid(a,grid,dim=1)+torch.log(s)
        ok=torch.isfinite(entropy)&(torch.abs(mass-1)<=1e-5)
        indices=first+positions.cpu().numpy()
        result[indices]=torch.where(ok,entropy,torch.full_like(entropy,float('nan'))).cpu().numpy()
        bandwidth[indices]=(s*h).cpu().numpy()
        if progress and (first==0 or (first//batch_size)%600==0):
            progress(min(first+batch_size,n_total),n_total)
    return result,bandwidth
