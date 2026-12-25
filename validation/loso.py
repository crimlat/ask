import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'models'),str(ROOT/'ablation')]
import training as tr
import ug_tcn,cnn,tcn,modules

def load(path,pair):
    with np.load(path,allow_pickle=False) as f:
        x,ids,g,k=[f[s] for s in ('X','uid','group','trial')]
    if not (len(x)==len(ids)==len(g)==len(k)) or len(set(k))!=len(k):
        raise ValueError('Trial keys must be unique and aligned')
    if len(pair)!=2 or pair[0]==pair[1] or not set(pair)<=set(g):
        raise ValueError('Two distinct groups are required')
    if not np.isfinite(x).all() or x.ndim!=3:raise ValueError('Invalid input')
    if any(len(set(g[ids==u]))!=1 for u in set(ids)):raise ValueError('Conflicting labels')
    rows=np.isin(g,pair)
    return x[rows],ids[rows],(g[rows]==pair[1]).astype(int),k[rows]

def model(kind,n,w,seed,variant):
    tr.seed(seed)
    if kind=='CNN':net=cnn.CNN()
    elif kind=='TCN':
        cnn.CNN()  # Preserve the original initialization sequence.
        net=tcn.TCN()
    elif kind=='UG-TCN':
        net=ug_tcn.Model(n)
        for block in net.blocks:block.direction_logit.requires_grad_(False)
        if w!=17:net.head=torch.nn.Linear(w*n*12,1)
        if variant:net=modules.ablate(net,variant)
    else:raise ValueError(kind)
    return net.to(tr.DEVICE)

def trees(x,y,ids,inner,valid,outer,test,seed):
    import lightgbm as lgb
    source=json.loads((ROOT/'models/lightgbm.json').read_text())
    base=source['parameters_common'] | {k:seed for k in
        ('seed','feature_fraction_seed','data_random_seed','bagging_seed')}
    def dataset(ix, reference=None):
        return lgb.Dataset(x[ix],label=y[ix],weight=tr.weights(y[ix],ids[ix]),reference=reference)
    choices=[]
    for profile in source['profiles']:
        params=base|{k:v for k,v in profile.items() if k!='name'}
        training=dataset(inner)
        fit=lgb.train(params,training,num_boost_round=source['max_boost_rounds'],
            valid_sets=[dataset(valid,training)],valid_names=['validation'],
            callbacks=[lgb.early_stopping(source['early_stopping_rounds'],verbose=False)])
        choices.append((fit.best_score['validation']['binary_logloss'],params,fit.best_iteration))
    _,params,rounds=min(choices,key=lambda a:a[0])
    return lgb.train(params,dataset(outer),num_boost_round=rounds).predict(x[test])

def fit(x,ids,y,seed=2026,kind='UG-TCN',variant=None):
    subjects=sorted(set(ids))
    pred=np.full(len(x),np.nan)
    flat=x.reshape(len(x),-1)
    for fold,u in enumerate(subjects,1):
        rest=np.array([v for v in subjects if v!=u])
        labels=np.array([y[ids==v][0] for v in rest])
        split=StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=4731+fold)
        train,validation=next(split.split(rest,labels))
        inner=np.flatnonzero(np.isin(ids,rest[train]))
        valid=np.flatnonzero(np.isin(ids,rest[validation]))
        outer=np.flatnonzero(ids!=u)
        test=np.flatnonzero(ids==u)
        if kind=='LightGBM':
            pred[test]=trees(flat,y,ids,inner,valid,outer,test,seed)
            continue
        def train_stage(ix,epochs,early):
            wt=tr.weights(y[ix],ids[ix])
            norm=tr.norm(flat[ix],wt)
            def scaled(j):return tr.scaled(flat[j],norm).reshape(-1,*x.shape[1:])
            net=model(kind,*x.shape[1:],seed,variant)
            val=(scaled(valid),y[valid],ids[valid]) if early else None
            best,_,_=tr.train(net,scaled(ix),y[ix],wt,epochs,val,seed)
            if early:return best
            net.eval()
            with torch.no_grad():
                return net(torch.as_tensor(scaled(test),device=tr.DEVICE)).sigmoid().cpu().numpy()
        epochs=train_stage(inner,100,True)
        pred[test]=train_stage(outer,epochs,False)
    if not np.isfinite(pred).all():raise ValueError('Missing predictions')
    return pred

def uncertainty(predictions, ids, y):
    subjects=sorted(set(ids))
    labels=np.array([y[ids==u][0] for u in subjects])
    accuracy=np.array([np.mean((predictions[ids==u]>=.5)==y[ids==u]) for u in subjects])
    counts=np.zeros((10000,len(subjects)),dtype=np.int16)
    rng=np.random.default_rng(91001)
    for c in (0,1):
        positions=np.flatnonzero(labels==c)
        draws=rng.choice(positions,size=(10000,len(positions)),replace=True)
        for row in range(10000):
            counts[row]+=np.bincount(draws[row],minlength=len(subjects))
    positive=np.flatnonzero(labels==1)
    negative=np.flatnonzero(labels==0)
    ba=.5*((counts[:,positive]@accuracy[positive])/len(positive)+(counts[:,negative]@accuracy[negative])/len(negative))
    scores=[predictions[ids==u] for u in subjects]
    sizes=np.array([len(s) for s in scores])
    kernel=np.zeros((len(positive),len(negative)))
    for i,s in enumerate(positive):
        for j,t in enumerate(negative):
            diff=scores[s][:,None]-scores[t][None,:]
            kernel[i,j]=(diff>0).sum()+.5*(diff==0).sum()
    cp,cn=counts[:,positive],counts[:,negative]
    auc=np.einsum('bi,ij,bj->b',cp,kernel,cn,optimize=True)/((cp@sizes[positive])*(cn@sizes[negative]))
    np.testing.assert_allclose(kernel.sum()/(sizes[positive].sum()*sizes[negative].sum()),roc_auc_score(y,predictions),atol=1e-12)
    low,high=np.quantile(ba,[.025,.975])
    alo,ahi=np.quantile(auc,[.025,.975])
    return dict(BA_low=float(low),BA_high=float(high),AUC_low=float(alo),AUC_high=float(ahi),
                CI_definition='10000 fixed-OOF stratified whole-subject bootstrap; no bootstrap retraining')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('output')
    p.add_argument('--pair',type=int,nargs=2,default=[1,3])
    p.add_argument('--model',choices=['UG-TCN','CNN','TCN','LightGBM'],default='UG-TCN')
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    x,ids,y,k=load(args.data,args.pair)
    pred=fit(x,ids,y,args.seed,args.model)
    pd.DataFrame(dict(trial=k,subject_uid=ids,y_true=y,score=pred)).to_csv(args.output,index=False)
    print(tr.ba(y,pred,ids),roc_auc_score(y,pred),uncertainty(pred,ids,y))
