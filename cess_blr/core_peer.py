"""Optional within-event update from other blinks in the same block.

Based on ITMS rank smoothing (10.1088/1741-2552/aa8d95, Sec. 2.2)
and a local energy comparison inspired by SPAR-EEG. This is a CESS
adaptation. No published implementation or published validation is implied.
"""
import numpy as np

from .core_selective import _weight
from .detect import lowpass, location_scale
from .estimate import taper
from .protected import protected_clean, PROFILE


def _rank_template(donors, fs):
    """Symmetric rank weights for the central half, normalized to unit sum."""
    n=len(donors)
    quantiles=(np.arange(n)+.5)/n
    weights=np.where((quantiles>=.25)&(quantiles<=.75),
                     .54+.46*np.cos(4*np.pi*(quantiles-.5)),0.)
    template=(weights/weights.sum()) @ np.sort(donors,axis=0)
    template=lowpass(template-template.mean(),fs,20.)
    fade=round(.20*fs)
    template[:fade]*=np.linspace(0,1,fade)
    template[-fade:]*=np.linspace(1,0,fade)
    return template


def _peer_update(x,y,info,fs,*,energy=True):
    """Keep Protected's decisions and outer writes. Only isolated peaks can be updated."""
    records=[]
    def finish(out,status):
        return out,dict(info,peer_adjustments=records,peer_status=status)
    if (info["filter_profile"]!=PROFILE or fs not in (200.,256.)
            or not info.get("adaptive") or len(info["events"])<5):
        return finish(y,"no_peer_model")
    radius=round(.7*fs)
    all_events=info["events"]+info["skipped"]
    quiet=np.ones(len(x),bool)
    for event in all_events:
        p=event["peak"]
        left=max(0,min(event["start"],p-radius))
        right=max(p+radius+1,event["end"])
        quiet[left:right]=False
    if quiet.sum()<2*fs:
        return finish(y,"short_background")
    center=np.median(x[quiet])
    low=lowpass(x-center,fs,12.)
    shift,sigma=location_scale(low[quiet],0.)
    background=np.mean(np.clip(low[quiet]-shift,-3*sigma,3*sigma)**2)
    if background<=np.finfo(float).tiny:
        return finish(y,"flat_background")
    eligible=[]
    for event in info["events"]:
        p=event["peak"]
        if p<radius or p+radius>=len(x):
            continue
        if any(other is not event and abs(other["peak"]-p)<=2*radius for other in all_events):
            continue
        segment=x[p-radius:p+radius+1]-center
        eligible.append((event,segment,np.sign(low[p]-shift)))
    out=y.copy()
    for event,segment,polarity in eligible:
        donors=[block for e,block,s in eligible if e is not event and polarity==s]
        if len(donors)<4:
            continue
        h=_rank_template(np.stack(donors),fs)
        p,a,b=event["peak"],event["start"],event["end"]
        a,b=max(a,p-radius),min(b,p+radius+1)
        # Estimate one amplitude with a free intercept on the central lobe.
        # Only the template term can be subtracted.
        l,r=max(a,p-round(.21*fs)),min(b,p+round(.25*fs)+1)
        if min(p-l,r-p-1)<round(.055*fs):
            continue
        region=slice(l-p+radius,r-p+radius)
        q=h[region]-h[region].mean()
        z=segment[region]-segment[region].mean()
        den=q@q
        if den<=np.finfo(float).tiny or z@z<=len(z)*background:
            continue
        coeff=(z@q)/den
        similarity=(z@q)/np.sqrt((z@z)*den)
        if similarity < .85:
            continue
        pred=coeff*h[a-p+radius:b-p+radius]
        old=x[a:b]-y[a:b]
        if old[p-a]*pred[p-a]<=0 or old@pred<=0:
            continue
        delta=(old-pred)*taper(b-a,.20)
        current,change=lowpass(np.column_stack((y[a:b]-center-shift,delta)),fs,12.).T
        if energy:
            # Do not raise a sub-baseline residual to hit an energy target.
            if current@current<=len(current)*background:
                continue
            weight=_weight(current,change,background)
            new=current+weight*change
            if weight<=0 or new@new>=current@current:
                continue
        else:
            weight=1.
        out[a+1:b-1]=y[a+1:b-1]+weight*delta[1:-1]
        records.append(dict(start=a,end=b,peak=p,peers=len(donors),weight=weight,
                            similarity=float(similarity),coefficient=float(coeff)))
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite peer output")
    return finish(out,"changed" if records else "no_accepted_candidate")


def peer_clean(x,fs=200.,*,filter_profile="unknown",strict_validated_fs=False):
    """Experimental single-channel core refinement under Protected's filter assumptions."""
    y,info=protected_clean(x,fs,filter_profile=filter_profile,strict_validated_fs=strict_validated_fs)
    return _peer_update(np.asarray(x,float),y,info,float(fs))
