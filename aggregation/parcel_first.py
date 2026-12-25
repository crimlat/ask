from entropy import np,t,entropy,low
from pathlib import Path
from scipy.io import loadmat
import sys
def estimate(x):
    edges=[0,13,37,52,57,69,83,100]
    raw=t.as_tensor(x,dtype=t.float64,device='cuda' if t.cuda.is_available() else 'cpu')
    kernel=t.fft.rfft(t.as_tensor(low(43.75)-low(26.25),device=raw.device),n=3072)
    fil=t.fft.irfft(t.fft.rfft(t.nn.functional.pad(raw,(0,220),mode='replicate'),n=3072)*kernel)[:,1220:2220]
    h=entropy(fil.unfold(1,200,50).reshape(-1,200)).reshape(100,17)
    return t.stack([h[l:r].mean(0) for l,r in zip(edges,edges[1:])]).cpu().numpy()
if __name__=='__main__':
    with np.load(sys.argv[1]) as f:
        meta={k:f[k] for k in ('trial','group','uid')}
    path=Path(sys.argv[2])
    values=[estimate(loadmat(path/str(g)/(key+'.mat'))['Value']) for key,g in zip(meta['trial'],meta['group'])]
    np.savez_compressed(sys.argv[3],X=values,**meta)
