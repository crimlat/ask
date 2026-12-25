from csd import geometry,laplacian,spectrum,np
import pandas as pd
import sys
def calculate(x,coords):
    sphere,unit,_=geometry(coords)
    operators=[laplacian(unit,sphere[3],m)[0] for m in [4,3]]
    return spectrum(x,operators,True)
if __name__=='__main__':
    np.save(sys.argv[3],calculate(np.load(sys.argv[1]),pd.read_csv(sys.argv[2])))
