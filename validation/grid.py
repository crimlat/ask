from itertools import combinations,product
from loso import Path,sys,ROOT,fit,load,pd,tr,roc_auc_score
sys.path.insert(0,str(ROOT/'connectivity'))
from assemble import build
from tempfile import TemporaryDirectory

if __name__=='__main__':
    src=Path(sys.argv[1])
    settings=[(200,50),(500,50),(500,125),(300,75),(300,50),(1000,1000)]
    with TemporaryDirectory() as tmp, open(sys.argv[2],'x') as out:
        print('condition,band,window,step,left,right,seed,BA,AUC',file=out)
        file=Path(tmp)/'x.npz'
        for condition,band,(w,s) in product(['consistent','inconsistent'],['Delta','Theta','Alpha','Beta','gamma'],settings):
            build(src,file,'kdede',condition,band,w,s)
            for pair in combinations([1,2,3],2):
                x,ids,y,k=load(file,pair)
                for seed in (2026,2027,2028):
                    p=fit(x,ids,y,seed)
                    print(condition,band,w,s,*pair,seed,tr.ba(y,p,ids),roc_auc_score(y,p),sep=',',file=out,flush=True)
