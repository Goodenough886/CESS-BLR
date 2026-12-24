"""Experimental support-restricted amplitude fits. Not part of the CLI.

Caller provides EB_Master intervals, protected output, and GSSD first-pass
weights from the same channel. Never accepts a target EEG or blink labels.
"""
from dataclasses import dataclass
import numpy as np
from .core_peer import _rank_template
from .estimate import taper
from .refine import intervals
from .core_apex import _apex_replace


@dataclass(frozen=True)
class Proposal:
    start: int
    stop: int
    peak: int
    sign: int


def proposals(x, fs, ranges, threshold, *, dual=False):
    """Map inclusive, 1-based 64 Hz EB_Master endpoints to Python samples."""
    out = []
    for j in range(2 if dual else 1):
        if not np.isfinite(threshold[j]) or threshold[j] <= 0:
            continue
        sign = 1-2*j
        for pair in ranges[j]:
            # MATLAB can store these small endpoints as unsigned integers.
            left,right = np.rint((np.asarray(pair,float)-1)*(fs/64.)).astype(int)
            if left < 0 or right >= len(x) or left >= right:
                raise ValueError("Invalid author interval")
            p = left + int(np.argmax(sign*x[left:right+1]))
            out.append(Proposal(int(left),int(right+1),int(p),sign))
    return sorted(out,key=lambda event:event.peak)


def fit_gain(h,z,center,fs,flanks):
    """Estimate amplitude without removing the intercept or filling a gap."""
    if flanks:
        # Lag from the short end of the Chang window family. This fixed lag
        # and central exclusion are project choices, not Chang's detector.
        lag, skip = round(6*fs/64), round(.050*fs)
        if len(h) <= lag:
            return None
        t = np.arange(len(h)-lag)-center
        left,right = t+lag < -skip, t > skip
        if min(left.sum(),right.sum()) < 2:
            return None
        dh,dz = h[lag:]-h[:-lag], z[lag:]-z[:-lag]
        if any(dh[k]@dz[k]<=0 for k in (left,right)):
            return None
        q,v = dh[left|right],dz[left|right]
    else:
        q,v = h-h.mean(),z-z.mean()
    norm = (q@q)*(v@v)
    if norm <= np.finfo(float).tiny or q@v < .85*np.sqrt(norm):
        return None
    return float((q@v)/(q@q))


def core_compare(x,old,mask,events,weight,fs=200):
    """Estimate from >=4 other same-sign isolated blinks. Never enlarge support.

    Returns two alternative outputs, plus indices of accepted centres.
    This is offline. Masks and weight are estimated from x only.
    """
    if fs != 200 or np.ndim(x)!=1 or not all(np.shape(v)==np.shape(x)
                                              for v in (mask,old,weight)):
        raise ValueError("Expected aligned 200 Hz records")
    if not all(np.isfinite(v).all() for v in (x,old,weight)) or np.any((weight<0)|(weight>1)):
        raise ValueError("Invalid input")
    mask = np.asarray(mask,bool)
    result = {k:old.copy() for k in ("Level","Flank")}
    accepted = {k:[] for k in result}
    radius = round(.7*fs)
    eligible = []
    for a,b in intervals(mask):
        # Both screens must agree. No proposal can add to Protected support.
        options = [e for e in events if a<=e.peak<b and weight[e.peak]>=.5]
        if not options:
            continue
        e = max(options,key=lambda v: v.sign*(x[v.peak]-np.median(x[a:b])))
        p = e.peak
        if p < radius or p+radius >= len(x) or min(p-a,b-p-1)<round(.055*fs):
            continue
        if (x[p]-old[p])*e.sign <= 0:
            continue
        eligible.append((a,b,e))
    isolated = [(a,b,e) for a,b,e in eligible
                if all(other is e or abs(e.peak-other.peak)>2*radius for _,_,other in eligible)]
    for a,b,e in isolated:
        donors = [x[o.peak-radius:o.peak+radius+1] for _,_,o in isolated
                  if o is not e and o.sign==e.sign]
        if len(donors)<4:
            continue
        template = _rank_template(np.stack(donors),fs)
        p = e.peak
        a,b = max(a,p-radius),min(b,p+radius+1)
        lo,hi = max(a,p-round(.21*fs)),min(b,p+round(.25*fs)+1)
        for name,y in result.items():
            gain = fit_gain(template[lo-p+radius:hi-p+radius],x[lo:hi],p-lo,fs,name=="Flank")
            if gain is None:
                continue
            pred = gain*template[a-p+radius:b-p+radius]
            prior = x[a:b]-old[a:b]
            if prior@pred<=0 or prior[p-a]*pred[p-a]<=0:
                continue
            y[a:b] += (prior-pred)*taper(b-a,.2)
            accepted[name].append(p)
    return result,accepted


def restricted_comparison(x,old,mask,events,weight3,bounded6,*,fs=200):
    """Post-hoc decomposition of the full-record residual-update experiment.

    All inputs are from one observation. No clean reference or labels.
    Apex6 uses a 100 ms radius at 200 Hz.
    Core6 replaces only tapered interiors of original supports. Extra6
    modifies previously untouched samples only on isolated EB proposals.
    """
    x = np.asarray(x,float)
    mask = np.asarray(mask,bool)
    if (fs != 200 or x.ndim != 1 or not all(np.shape(a)==x.shape for a in (mask,old,weight3,bounded6))
            or not all(np.isfinite(a).all() for a in (x,old,weight3,bounded6))
            or np.any((weight3<0)|(weight3>1))):
        raise ValueError("Inconsistent inputs")
    core = old.copy()
    if not np.any(bounded6):
        return {k:old.copy() for k in ("Apex6","Core6","Extra6","Combined6")},[]
    apex = _apex_replace(x,old,mask,bounded6)[0]
    extra = old.copy()
    for l,r in intervals(mask):
        core[l:r] += taper(r-l,.2)*(x[l:r]-old[l:r]-bounded6[l:r])
    touched = np.zeros(len(x),bool)
    accepted = []
    for e in sorted(events,key=lambda v:-weight3[v.peak]):
        if not 0<=e.start<=e.peak<e.stop<=len(x):
            raise ValueError("Invalid proposed interval")
        p,s = e.peak,slice(e.start,e.stop)
        if (weight3[p]<.5 or e.sign*bounded6[p]<=0 or mask[s].any() or
                touched[s].any() or np.any(old[s]!=x[s]) or e.stop-e.start<3):
            continue
        extra[s] -= taper(e.stop-e.start,.2)*bounded6[s]
        touched[s] = True
        accepted.append(p)
    combined = np.where(mask,core,extra)
    return dict(Core6=core,Extra6=extra,Combined6=combined,Apex6=apex),accepted
