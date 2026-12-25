from itertools import combinations
import numpy as np
from scipy.signal import hilbert
PAIRS=np.array(list(combinations(range(7),2))).T
def correlation(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    denominator = np.sqrt((a*a).sum(-1) * (b*b).sum(-1))
    return np.divide((a*b).sum(-1), denominator, out=np.zeros_like(denominator), where=denominator>0)

def distance_correlation(x):
    # Biased empirical distance correlation on scalar raw band-limited samples.
    distance = abs(x[..., :, None] - x[..., None, :])
    centered = distance - distance.mean(-1, keepdims=True) - distance.mean(-2, keepdims=True) + distance.mean((-1,-2),keepdims=True)
    centered = centered.reshape(*x.shape[:-1], -1)
    covariance = np.einsum('nwi,mwi->wnm', centered, centered, optimize=True) / centered.shape[-1]
    variance = np.diagonal(covariance, axis1=-2, axis2=-1)
    denominator = np.sqrt(variance[..., :, None] * variance[..., None, :])
    squared = np.divide(covariance, denominator, out=np.zeros_like(covariance), where=denominator>0)
    return np.sqrt(np.maximum(squared[:,PAIRS[0],PAIRS[1]].T,0))

def estimate(z, raw):
    a, b = z[PAIRS[0]], z[PAIRS[1]]
    cross = a * b.conj()
    coherence_denominator = np.sqrt((abs(a)**2).mean(-1)*(abs(b)**2).mean(-1))
    imaginary = np.divide(abs(cross.mean(-1).imag), coherence_denominator,
                          out=np.zeros_like(coherence_denominator), where=coherence_denominator>0)
    im = cross.imag
    numerator = im.sum(-1)**2 - (im**2).sum(-1)
    denominator = abs(im).sum(-1)**2 - (im**2).sum(-1)
    # Scale-relative tolerance, since physical EEG amplitudes are very small.
    usable = denominator > np.maximum(abs(im).sum(-1)**2, np.finfo(float).tiny)*1e-12
    debiased = np.divide(numerator, denominator, out=np.zeros_like(denominator), where=usable)
    envelope = correlation(abs(a), abs(b))
    b_orth_a = abs((b*a.conj()/np.maximum(abs(a),np.finfo(float).tiny)).imag)
    a_orth_b = abs((a*b.conj()/np.maximum(abs(b),np.finfo(float).tiny)).imag)
    corrected = .5*(abs(correlation(abs(a),b_orth_a))+abs(correlation(abs(b),a_orth_b)))
    return np.stack([imaginary, debiased, envelope, corrected, distance_correlation(raw)])
def phase(z):
    amplitude = abs(z)
    unit = z / np.maximum(amplitude, np.finfo(float).tiny)
    a, b = PAIRS
    cross = unit[a] * unit[b].conj()
    cross = np.lib.stride_tricks.sliding_window_view(cross[:, 1000:2000], 200, axis=-1)[:, ::50]
    mean = cross.mean(-1)
    denominator = np.sqrt(np.maximum(0, 1 - mean.real**2))
    corrected = np.divide(abs(mean.imag), denominator, out=np.zeros_like(denominator), where=denominator>1e-12)
    return np.stack([abs(mean), np.minimum(corrected, 1)])
def features(x):
    assert x.shape==(7,2000)
    z=hilbert(x,axis=-1)
    def windows(v):
        return np.lib.stride_tricks.sliding_window_view(v[:,1000:],200,axis=-1)[:,::50]
    v=estimate(windows(z),windows(x))
    return dict(zip(['iCoh','wPLI2','AEC','AECc','dCor','PLV','ciPLV'],[*v,*phase(z)]))
