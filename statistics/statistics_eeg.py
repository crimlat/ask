import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
import statsmodels.api as sm
from itertools import combinations

COV='age gender education hypertension diabetes smoking alcohol'.split()
NETWORKS='CON DMN DAN LIM SVAN SMN VN'.split()

def subjects(path):
    with np.load(path,allow_pickle=False) as d:
        x,ids,groups=d['X'],d['uid'],d['group']
    if not np.isfinite(x).all(): raise ValueError('Invalid measurements')
    u=np.unique(ids)
    if any(len(set(groups[ids==i]))!=1 for i in u):raise ValueError('Conflicting group')
    return u,np.array([groups[ids==i][0] for i in u]),np.stack([x[ids==i].mean(0) for i in u])

def hedges(a,b,axis=-1):
    n,m = a.shape[axis],b.shape[axis]
    sd = np.sqrt(((n-1)*a.var(axis=axis,ddof=1)+(m-1)*b.var(axis=axis,ddof=1))/(n+m-2))
    return (1-3/(4*(n+m)-9))*(a.mean(axis=axis)-b.mean(axis=axis))/sd

def contrasts(frame,value,extra=()):
    if not frame.index.is_unique:raise ValueError('Repeated subject')
    frame=frame.assign(response=value)
    rows=[]
    for left,right in combinations(sorted(frame.group.unique()),2):
        d=frame[frame.group.isin([left,right])]
        X=sm.add_constant(d[COV+list(extra)].astype(float).assign(g=d.group.eq(left).astype(float)))
        fit=sm.OLS(d.response,X,missing='raise').fit(cov_type='HC3',use_t=True)
        if fit.model.rank!=X.shape[1]:raise ValueError('Check design rank')
        rows.append([left,right,fit.params.g,*fit.conf_int().loc['g'],fit.pvalues.g])
    out=pd.DataFrame(rows,columns=['left','right','beta','low','high','p'])
    return out.assign(q=bh(out.p))

def max_t(a,b,iterations=10000,seed=2026):
    def statistic(l,r):
        return (l.mean(0)-r.mean(0))/np.sqrt(l.var(0,ddof=1)/len(l)+r.var(0,ddof=1)/len(r))
    observed=abs(statistic(a,b))
    if not np.isfinite(observed).all():raise ValueError('Undefined t')
    rng=np.random.default_rng(seed)
    joined=np.concatenate([a,b])
    count=np.zeros_like(observed)
    for _ in range(iterations):
        v=rng.permutation(joined)
        count+=np.max(abs(statistic(v[:len(a)],v[len(a):])))>=observed
    return (count+1)/(iterations+1)

if __name__=='__main__':
    import sys
    _,g,x=subjects(sys.argv[1])
    v=x.mean(-1)
    a,b=v[g==1],v[g==3]
    rng=np.random.default_rng(2026)
    boot=hedges(rng.choice(a,size=(10000,len(a))),rng.choice(b,size=(10000,len(b))),axis=1)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    pd.DataFrame(dict(g=hedges(a,b,0),low=lo,high=hi,p_maxT=max_t(a,b))).to_csv(sys.argv[2],index=False)
