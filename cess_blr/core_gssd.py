"""Exploratory implementation of Mourad (2018), doi 10.1049/iet-spr.2017.0344.

Input is one already low-pass filtered signal (microvolts). Table 1 is
implemented with the optional beta stop. This is not the author's code.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GSSDResult:
    artifact: np.ndarray
    first: np.ndarray
    weight: np.ndarray
    iterations: tuple


def knee(level):
    """Eq. 13. Squared group energies sorted in descending order."""
    a = np.sort(level)[::-1]
    line = np.linspace(a[0],a[-1],len(a))
    # The distance denominator is constant across all points.
    return a[np.argmax(np.abs(a-line))]


def group_power(y, m):
    """Eqs. 6 and 9, alpha=0.1. Define nonexistent neighbours to be zero."""
    e = y*y
    e[1:-1] -= .9*y[:-2]*y[2:]
    i = np.arange(len(y))
    lo, hi = np.maximum(i-m,0), np.minimum(i+m+1,len(y))
    sums = np.concatenate(([0.],np.cumsum(e)))
    return (sums[hi]-sums[lo])/(hi-lo)


def gssd(low, m=50, *, beta=50., outer=10, inner=100, tol=1.e-3, residual_update=False):
    """Estimate the artefact. The first-pass weight is returned for diagnostics.

    Both inner and outer relative tolerance are set to 1e-3. Per Table 1,
    step 3(c)(iv) multiplies the original filtered signal, not the residual.
    Set residual_update=True for a separate, bounded project variant.
    In the zero-over-zero case use zero artifact weight.
    """
    low = np.asarray(low,float)
    if (low.ndim!=1 or len(low)<3 or not np.isfinite(low).all()
            or not isinstance(m,(int,np.integer)) or m<1 or m>=len(low)
            or not np.isfinite(beta) or beta<0 or outer<1 or inner<1 or tol<=0):
        raise ValueError("Invalid GSSD input")
    # Fix the lowpass representation to 1 pV. Otherwise sub-pV changes
    # across filtfilt implementations can switch the sorted knee index.
    low = np.round(low,6)
    estimate = np.zeros_like(low)
    first, weights = estimate.copy(), estimate.copy()
    residual = low.copy()
    counts = []
    for j in range(outer):
        if np.max(np.abs(residual)) <= beta:
            break
        y = residual
        for k in range(inner):
            level = group_power(y,m)**2
            denom = level+knee(level)
            w = np.divide(level,denom,out=np.zeros_like(level),where=denom>0)
            update = w*(residual if residual_update else low)
            converged = np.linalg.norm(update-y) <= tol*np.linalg.norm(y)
            y = update
            if converged:
                break
        counts.append(k+1)
        if j==0:
            first,weights = y.copy(),w.copy()
        estimate += y
        nxt = low-estimate
        if np.linalg.norm(nxt-residual) <= tol*np.linalg.norm(residual):
            break
        residual = nxt
    if not np.isfinite(estimate).all():
        raise FloatingPointError("GSSD diverged")
    return GSSDResult(estimate,first,weights,tuple(counts))
