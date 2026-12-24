"""Experimental downstream controller for single-channel CESS-BLR. No external sensors."""
import numpy as np
from dataclasses import replace
from cess_blr.strict_local import strict_local_clean,apply_profile,strict_local_profile
from cess_blr.core import process_epoch
from cess_blr.optimized import optimized_config
from cess_blr.refine import intervals
from features import measure
from selective import decide
GROUPS=['A0','NoP2','P2Only','Gate','Gain','Full','V2Gate','V2']
def _blend(x,y,d,rows,method):
    out=x.copy()
    allowed=np.zeros(len(x),dtype=bool)
    kept=[]
    for e,r in zip(d['events'],rows,strict=True):
        f={'P2Only':float(not r['pass2'] or r['decision']=='keep'),
           'Gate':float(r['decision']=='keep'),'Gain':r['gain_if_kept'],'Full':r['factor'],'V2Gate':float(r['status2']=='keep'),'V2':r['gain2']}[method]
        if f==0.:continue
        sl=slice(e['start']+1,e['end']-1)
        if np.any(allowed[sl]):raise RuntimeError("Overlapping intervals")
        allowed[sl]=True
        out[sl]=y[sl] if f==1. else x[sl]+f*(y[sl]-x[sl])
        kept.append(dict(e,rank_score=r['score'],control_gain=f))
    assert np.array_equal(out[~allowed],x[~allowed]) and np.isfinite(out).all()
    return out,dict(d,events=kept,write_intervals=intervals(allowed),processed_count=len(kept),audit=rows,controller=method)
def controlled_clean(x,fs=200.,*,method='Full'):
    """Return corrected float64 block and audit. Validated protocol uses 30 s windows at 200 Hz."""
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or fs!=200 or len(x)<=600:
        raise ValueError('Expected one finite 200 Hz EEG vector, longer than 3 seconds')
    if method not in GROUPS:raise ValueError('Unknown policy')
    if method=='NoP2':
        return apply_profile(x,200,process_epoch(x,replace(optimized_config(200),second_pass=False)),strict_local_profile())
    y,d=strict_local_clean(x,200)
    if method=='A0':return y,d
    rows=decide(measure(x,d))
    return _blend(x,y,d,rows,method)
def variants(x,check=False):
    y,d=strict_local_clean(x,200)
    rows=decide(measure(x,d))
    m={'A0':(y,d),'NoP2':controlled_clean(x,method='NoP2')}
    for k in GROUPS[2:]:
        m[k]=_blend(x,y,d,rows,k)
        if check:assert np.array_equal(m[k][0],controlled_clean(x,method=k)[0])
    return m
