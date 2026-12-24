"""Experimental within-event fit, layered on the frozen Protected pipeline.

The energy objective is adapted from SPAR-EEG (10.1109/TNSRE.2026.3734253).
Here it blends two artifact candidates, not singular-spectrum components.
The existing filtered blink family is reused. No additional channels required.
"""
import numpy as np

from scipy.optimize import nnls

from .adaptive import adaptive_clean
from .detect import location_scale, lowpass
from .estimate import taper
from .protected import _extend_protected, _fit_core, _bank, PROFILE


def _weight(a, delta, power):
    """Minimize squared log-energy mismatch plus a penalty for changing a.

    a is the background-centered current residual. delta is the fixed change
    in the alternate output. Evaluate every feasible blend on a closed grid.
    """
    grid = np.linspace(0., 1., 101)
    energy = (a @ a + 2 * grid * (a @ delta) + grid**2 * (delta @ delta)) / len(a)
    objective = np.log(np.maximum(energy / power, 1.e-12))**2 + 1.e-3 * grid**2
    return float(grid[np.argmin(objective)])


def _mixture(x, event, fs, fit):
    """Fit a same-polarity mixture. Leave the fitted intercept in the EEG."""
    p,a,b=event["peak"],event["start"],event["end"]
    u,v=max(a,p-round(.21*fs)),min(b,p+round(.25*fs)+1)
    _,bank=_bank(fs)
    center=bank.shape[1]//2
    h=bank[:,center+u-p:center+v-p].T
    z=x[u:v]
    h=h-h.mean(axis=0)
    z=z-z.mean()
    norms=np.linalg.norm(h,axis=0)
    sign=np.sign(fit.area)
    # Unit columns and a small positive ridge give a unique regularized fit.
    design=np.vstack((h/norms,np.sqrt(.001)*np.eye(len(norms))))
    target=np.r_[sign*z,np.zeros(len(norms))]
    try:
        coef,_=nnls(design,target)
    except RuntimeError:
        return None
    return sign * (coef/norms) @ bank[:,center+a-p:center+b-p]


def _modify(x, y, info, fs, *, energy=True):
    """Use the same immutable event list and original writes as Protected."""
    records = []
    def finish(out, reason):
        return out, dict(info, core_adjustments=records, core_status=reason)
    if (info["filter_profile"] != PROFILE or fs not in (200., 256.)
            or not info.get("adaptive") or not info["events"]):
        return finish(y, "unavailable")
    # Use only background separated from all candidate events. Estimate
    # low-band energy from raw data with a guard around the event support.
    mask = np.ones(len(x), bool)
    for e in info["events"] + info["skipped"]:
        left = min(e["start"]-round(.1*fs), e["peak"]-round(.6*fs))
        right = max(e["end"]+round(.1*fs), e["peak"]+round(.6*fs)+1)
        mask[max(0,left):right] = False
    if mask.sum() < 2*fs:
        return finish(y, "short_background")
    center, scale = location_scale(x[mask], 0.)
    if scale <= np.finfo(float).tiny**.5:
        return finish(y, "flat_background")
    bg = lowpass(x-center, fs, 12.)[mask]
    mu, sigma = location_scale(bg, 0.)
    power = np.mean(np.clip(bg-mu, -3*sigma, 3*sigma)**2)
    if power <= np.finfo(float).tiny:
        return finish(y, "no_low_band")
    out = y.copy()
    for j,e in enumerate(info["events"]):
        a,b,p = e["start"],e["end"],e["peak"]
        fit = _fit_core(x,e,j,fs,scale)
        if fit is None:
            continue
        pred = _mixture(x,e,fs,fit)
        if pred is None:
            continue
        old = x[a:b]-y[a:b]
        # Reject contradictory candidates. Leave both endpoints untouched.
        if pred[p-a]*old[p-a] <= 0 or pred @ old <= 0:
            continue
        delta = (old-pred) * taper(b-a, .20)
        current, change = lowpass(np.column_stack((y[a:b]-center-mu, delta)), fs, 12.).T
        coef = _weight(current,change,power) if energy else 1.
        if coef == 0:
            continue
        out[a+1:b-1] = y[a+1:b-1] + coef*delta[1:-1]
        records.append(dict(start=a, end=b, peak=p, weight=coef, seed_width=fit.width,
                            before_ratio=float(current@current/len(current)/power),
                            after_ratio=float(np.mean((current+coef*change)**2)/power)))
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite core adjustment")
    return finish(out,"changed" if records else "no_accepted_candidate")


def selective_clean(x, fs=200., *, filter_profile="unknown", strict_validated_fs=False):
    """Return experimental output and diagnostics. Same input contract as protected_clean."""
    base,d = adaptive_clean(x,fs,strict_validated_fs=strict_validated_fs)
    raw = np.asarray(x,float)
    y,info = _extend_protected(raw,base,d,float(fs),filter_profile)
    return _modify(raw,y,info,float(fs))
