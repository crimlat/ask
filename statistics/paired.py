import numpy as np
from sklearn.metrics import roc_auc_score
import pandas as pd
import sys

def compare(first,second,iterations=10000,seed=2026):
    def scores(path):
        return pd.read_csv(path).set_index(['subject_uid','trial','y_true'],verify_integrity=True).score.sort_index()
    a,b=scores(first),scores(second)
    if not a.index.equals(b.index):raise ValueError('Pairing requires identical trial keys')
    ids,trial,y=map(np.asarray,zip(*a.index))
    u=np.unique(ids)
    labels=np.array([y[ids==j][0] for j in u])
    if any(len(set(y[ids==j]))!=1 for j in u):raise ValueError('Inconsistent group')
    rng=np.random.default_rng(seed)
    diff=np.zeros((iterations+1,2))
    draws=[]
    for c in [0,1]:
        group=u[labels==c]
        draws.append(np.vstack([group,rng.choice(group,size=(iterations,len(group)))]))
    for p,sign in [(a.values,1),(b.values,-1)]:
        pos,neg=[[p[ids==s] for s in u[labels==c]] for c in [1,0]]
        for c in [0,1]:
            acc=np.array([((p[ids==s]>=.5)==c).mean() for s in u[labels==c]])
            ix=np.searchsorted(u[labels==c],draws[c])
            diff[:,0]+=sign*.5*acc[ix].mean(1)
        kernel=np.array([[(np.greater.outer(i,j)+.5*np.equal.outer(i,j)).mean() for j in neg] for i in pos])
        counts=[np.stack([(d==s).sum(1)*(ids==s).sum() for s in u[labels==c]],axis=1) for c,d in enumerate(draws)]
        negw,posw=[q/q.sum(1,keepdims=True) for q in counts]
        auc=((posw@kernel)*negw).sum(1)
        np.testing.assert_allclose(auc[0],roc_auc_score(y,p))
        diff[:,1]+=sign*auc
    return np.vstack([diff[0],np.quantile(diff[1:],[.025,.975],axis=0)])

if __name__=='__main__':
    print('Columns: BA, AUC. Rows: difference, lower, upper')
    print(compare(sys.argv[1],sys.argv[2]))
