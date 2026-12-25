import numpy as np
from numpy.polynomial.legendre import legval
from scipy.fft import rfft
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.signal import get_window,periodogram
FS=1000
LAMBDA=1e-5
TERMS=50
def geometry(coords):
    xyz = coords[['X','Y','Z']].to_numpy(float) / 1000
    # Fit a common sphere using the archived layout and radial residuals.
    coeff = np.linalg.lstsq(np.c_[2*xyz,np.ones(len(xyz))],np.sum(xyz**2,axis=1),rcond=None)[0]
    center = coeff[:3]
    initial = np.r_[center,np.sqrt(coeff[-1]+center@center)]
    def radial_error(sphere):
        return np.linalg.norm(xyz-sphere[:3],axis=1)-sphere[3]
    fit = least_squares(radial_error,initial,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    assert fit.success and .05<fit.x[3]<.14
    relative = xyz-fit.x[:3]
    unit = relative/np.linalg.norm(relative,axis=1,keepdims=True)
    return fit.x,unit,radial_error(fit.x)

def laplacian(unit,radius,m):
    """Perrin spherical splines, using the positive CSD (negative Laplacian) convention."""
    n = np.arange(1,TERMS+1,dtype=float)
    degree = n*(n+1)
    factors = (2*n+1)/(4*np.pi*degree**m)
    angles = np.clip(unit@unit.T,-1,1)
    g = legval(angles,np.r_[0,factors])
    h = legval(angles,np.r_[0,factors*degree])
    total = len(unit)
    a = g+LAMBDA*np.eye(total)
    system = np.block([[a,np.ones((total,1))],[np.ones((1,total)),np.zeros((1,1))]])
    solution = solve(system,np.r_[np.eye(total),np.zeros((1,total))],assume_a='sym')[:-1]
    transform = h@solution/radius**2
    # Independent sum-constrained form used by the documented MNE algorithm.
    inverse = np.linalg.inv(a)
    column_total = inverse.sum(axis=0)
    centered = np.eye(total)-np.ones((total,total))/total
    fitted = inverse@centered
    reference = h@(fitted-np.outer(column_total,fitted.sum(axis=0)/column_total.sum()))/radius**2
    np.testing.assert_allclose(transform,reference,atol=2e-8,rtol=1e-9)
    reference_error = float(np.max(abs(transform.sum(axis=1))))
    assert reference_error<1e-7
    expected = 2*unit/radius**2
    ratio = (transform@unit)/np.linalg.norm(expected,axis=0)
    harmonic_error = np.linalg.norm(ratio-expected/np.linalg.norm(expected,axis=0),axis=0)
    assert max(harmonic_error)<.15
    return transform,dict(reference_invariance_max_abs=reference_error,degree1_relative_error=harmonic_error.tolist())

def spectrum(waves,operators,verify):
    hann = get_window('hann',FS)
    fourier = rfft((waves-waves.mean(axis=-1,keepdims=True))*hann,axis=-1)[:,:,1:81]
    scale = 2/(FS*np.dot(hann,hann))
    layers = [(abs(fourier)**2).mean(axis=0)*scale]
    flattened = fourier.transpose(1,0,2).reshape(len(operators[0]),-1)
    for matrix in operators:
        transformed = (matrix@flattened).reshape(fourier.shape[1],fourier.shape[0],-1)
        layers.append((abs(transformed)**2).mean(axis=1)*scale)
    if verify:
        for layer,matrix in zip(layers,[np.eye(waves.shape[1]),*operators]):
            _,direct = periodogram(matrix@waves,fs=FS,window='hann',detrend='constant',scaling='density',axis=-1)
            np.testing.assert_allclose(layer,direct[:,:,1:81].mean(axis=0),rtol=2e-10,atol=1e-14)
    return np.stack(layers)
