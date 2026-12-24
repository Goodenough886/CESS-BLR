"""One recommended experimental CESS-BLR variant. Import clean() from this directory."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .boundary import (_detect, _write_taper, _reach, optimized_config, strict_local_profile,
                      apply_profile, evaluate_given)
from cess_blr.refine import intervals

def clean(x,fs=200.):
    """Offline, single-channel real input. Output is float64 with write-support metadata.
    The existing two detector passes remain fixed. A tail is extended only when the
    measured slow wave and proposed subtraction both oppose the peak.
    """
    raw=np.asarray(x)
    if raw.ndim!=1 or raw.size<16 or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError("Expected one finite real-valued channel, at least 16 samples")
    cfg=optimized_config(fs)
    z=raw.astype(np.float64,copy=False)
    if np.ptp(z)==0:
        return z.copy(),dict(events=[],processed_count=0,write_intervals=[],tail_points=0)
    candidates,gate,goals=_detect(z,cfg,True,None)
    first=evaluate_given(z,cfg,candidates,gate)
    full,d=apply_profile(z,float(fs),first,strict_local_profile())
    out=full.copy()
    _write_taper(z,out,d,goals,cfg)
    d['tail_points']=0
    if not goals or not d['events']:return out,d
    y=gate['centered'];sigma=max(gate['sigma_bg'],1.e-20)
    w=max(1,round(cfg.fs*cfg.quiet_s))
    support=np.zeros(len(z),bool)
    for a,b in d['write_intervals']:support[a:b]=True
    extra=np.zeros(len(z),bool)
    for ev in d['events']:
        p=ev['peak'];pol=np.sign(y[p]);i=ev['fit_start'];j=ev['fit_end']
        left=ev['goal_start'];right=ev['goal_end']
        for side,gap,start,step in ((y[p::-1],left-i,left,-1),(y[p:],j-right,right-1,1)):
            if gap<2:continue
            length=round(_reach(side,cfg))
            k=np.arange(1,min(gap,length))
            if k.size==0:continue
            idx=start+step*k
            a=max(i,int(idx.min())-w);b=min(j,int(idx.max())+w+1)
            v=np.stack([y[a:b],z[a:b]-full[a:b]])
            u=uniform_filter1d(v,size=w,axis=1,mode='nearest')[:,idx-a]
            strength=np.min(-pol*u,axis=0)/sigma
            t=np.clip((strength-.5)/1.5,0.,1.)
            alpha=t*t*(3.-2.*t)
            taper=.5+.5*np.cos(np.pi*k/length)
            proposal=z[idx]+(full[idx]-z[idx])*taper
            before=out[idx]
            out[idx]=before+alpha*(proposal-before)
            extra[idx]=out[idx]!=before
        changed=np.flatnonzero(extra[i:j])+i
        ev['tail_points']=len(changed)
        if len(changed):
            ev['start']=min(ev['start'],int(changed.min())-1)
            ev['end']=max(ev['end'],int(changed.max())+2)
        assert i<=ev['start']<=p<ev['end']<=j
    support|=extra
    if (support[0] or support[-1] or not np.array_equal(z[~support],out[~support])
            or not np.isfinite(out).all()):
        raise ArithmeticError("Unexpected write beyond the allowed support")
    d['tail_points']=int(extra.sum());d['write_intervals']=intervals(support)
    return out,d
