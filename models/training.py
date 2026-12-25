import random
import numpy as np
import torch
from torch import nn
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)

def weights(y,ids):
    w=np.zeros(len(y))
    for c in [0,1]:
        us=np.unique(ids[y==c])
        for u in us:
            mask=ids==u;w[mask]=1/(len(us)*mask.sum())
    return w*len(w)/w.sum()

def norm(x,w):
    mean=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w));sd[sd<1e-8]=1
    return mean,sd

def scaled(x,n):return ((x-n[0])/n[1]).astype(np.float32)

def ba(y,p,ids):return float(np.mean([np.mean([((p[ids==u]>=.5)==y[ids==u]).mean() for u in np.unique(ids[y==c])]) for c in [0,1]]))

def train(m,x,y,w,epochs,validation=None,value=2026):
    xt=torch.as_tensor(x,device=DEVICE)
    yt=torch.as_tensor(y,dtype=torch.float32,device=DEVICE);wt=torch.as_tensor(w,dtype=torch.float32,device=DEVICE)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(value);best=-1;best_epoch=0;stale=0;history=[]
    if validation is not None:
        vx,vy,vi=validation;vxt=torch.as_tensor(vx,device=DEVICE)
    for epoch in range(1,epochs+1):
        m.train();permutation=rng.permutation(len(x));total=0
        for start in range(0,len(x),512):
            ix=torch.as_tensor(permutation[start:start+512],device=DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits=m(xt[ix]);loss=(nn.functional.binary_cross_entropy_with_logits(logits,yt[ix],reduction='none')*wt[ix]).mean()
            assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);optimizer.step()
            total+=float(loss.detach())*len(ix)
        row={'epoch':epoch,'training_weighted_loss':total/len(x)}
        if validation is not None:
            m.eval()
            with torch.no_grad():p=m(vxt).sigmoid().cpu().numpy()
            score=ba(vy,p,vi);row['validation_BA']=score
            if score>best+1e-5:best=score;best_epoch=epoch;stale=0
            else:stale+=1
            history.append(row)
            if epoch>=15 and stale>=15:break
        else:history.append(row)
    return max(best_epoch,1),best,history
