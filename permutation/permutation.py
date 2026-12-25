from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
from loso import load,fit,np,tr

def permute(ids,y,rng):
    subjects,index=np.unique(ids,return_inverse=True)
    labels=np.array([y[ids==u][0] for u in subjects])
    return rng.permutation(labels)[index]

if __name__=='__main__':
    x,ids,y,k=load(sys.argv[1],[1,3])
    observed=tr.ba(y,fit(x,ids,y),ids)
    rng=np.random.default_rng(20261119)
    null=[]
    with open(sys.argv[2],'x') as out:
        print('permutation,BA',file=out)
        for i in range(1000):
            labels=permute(ids,y,rng)
            null.append(tr.ba(labels,fit(x,ids,labels),ids))
            print(i+1,null[-1],sep=',',file=out,flush=True)
    print('Observed BA',observed,'p',(1+np.count_nonzero(np.array(null)>=observed))/1001)
