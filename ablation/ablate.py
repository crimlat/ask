from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
from loso import load,fit,np,pd

def cases(x):
    yield 'full',x,None
    yield 'global',x.mean(axis=1,keepdims=True),None
    yield 'centered',x-x.mean(axis=1,keepdims=True),None
    for name in 'NoDelta NoDeltaGate NoNodeEmbedding NoTemporal NoGraph NoDynamicAdjacency NoNeighborhood NoContrast NoGraphGate MeanReadout'.split():
        yield name,x,name
    for i in range(x.shape[1]):
        yield f'network_{i+1}',np.delete(x,i,axis=1),None
    for j in range(x.shape[2]):
        a=x.copy()
        a[:,:,j]=0
        yield f'window_{j+1}',a,None
        for i in range(x.shape[1]):
            a=x.copy()
            a[:,i,j]=0
            yield f'feature_{i+1}_{j+1}',a,None

if __name__=='__main__':
    x,ids,y,k=load(sys.argv[1],[1,3])
    assert x.shape[1:]==(7,17)
    out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    for name,data,variant in cases(x):
        score=fit(data,ids,y,variant=variant)
        pd.DataFrame(dict(trial=k,subject_uid=ids,y_true=y,score=score)).to_csv(out/(name+'.csv'),index=False)
