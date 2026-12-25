import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'statistics'))
from statistics_eeg import subjects,NETWORKS,COV,contrasts
import numpy as np
import pandas as pd
from scipy.stats import rankdata,t,false_discovery_control as bh

def partial(x,y,c):
    z=np.c_[np.ones(len(y)),rankdata(c,axis=0)]
    values=rankdata(np.column_stack([x,y]),axis=0)
    resid=values-z@np.linalg.lstsq(z,values,rcond=None)[0]
    df=len(y)-np.linalg.matrix_rank(z)-1
    if df<=0:raise ValueError('Insufficient degrees of freedom')
    rho=np.corrcoef(resid.T)[:-1,-1]
    p=2*t.sf(abs(rho)*np.sqrt(df/(1-rho*rho)),df)
    return pd.DataFrame(dict(rho=rho,p=p,q=bh(p)))

def analyse(data,clinical,target):
    u,g,v=subjects(data)
    d=pd.read_csv(clinical,dtype={'subject_uid':str}).set_index('subject_uid',verify_integrity=True).loc[u]
    if d[COV+[target]].isna().any().any():raise ValueError('Missing covariate or endpoint')
    out=[]
    for group in sorted(set(g)):
        rows=g==group
        x=v[rows]
        m=x.mean(-1)
        variants={'BH7':(m,NETWORKS),'BH3':(np.c_[m.mean(1),m[:,2],m[:,1]],['Global','DAN','DMN']),
                  'BH119':(x.reshape(len(x),-1),[f'{n}_{w+1}' for n in NETWORKS for w in range(17)])}
        for family,(a,names) in variants.items():
            z=partial(a,d.loc[rows,target].values,d.loc[rows,COV].values)
            out.append(z.assign(group=group,family=family,feature=names,endpoint=target))
    return pd.concat(out,ignore_index=True)

if __name__=='__main__':
    analyse(*sys.argv[1:4]).to_csv(sys.argv[4],index=False)
