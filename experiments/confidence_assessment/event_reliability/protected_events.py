"""Additional exploratory operating point. The two event types have different loss tradeoffs."""
import numpy as np
from controller import controlled_clean, GROUPS as BASE, variants as original, _blend
from policy import ramp
from cess_blr.refine import intervals
GROUPS=BASE+['Guard']
def action(r):
    if r['pass2']:
        if r['status2']!='keep':return 'review_'+r['status2'],0.
        return 'partial_rescue',.25+.25*ramp(r['score'],.65,.90)
    if r['score']<.43:return 'review_low_seed',0.
    return 'full_seed' if r['score']>=.58 else 'partial_seed',.50+.50*ramp(r['score'],.43,.58)
def blend_guard(x,y,d,rows):
    out=x.copy();accepted=[];mask=np.zeros(len(x),bool)
    for f,e in zip(rows,d['events'],strict=True):
        reason,g=action(f)
        f.update(action=reason,guard_gain=g)
        if g==0.:continue
        sl=slice(f['start']+1,f['end']-1)
        if np.any(mask[sl]):raise ValueError("Overlapping A0 intervals")
        out[sl]=y[sl] if g==1. else x[sl]+g*(y[sl]-x[sl])
        mask[sl]=True
        accepted.append(dict(e,control_gain=g,rank_score=f['score'],action=reason))
    assert np.array_equal(out[~mask],x[~mask]) and np.isfinite(out).all()
    return out,dict(d,events=accepted,processed_count=len(accepted),write_intervals=intervals(mask),audit=rows,controller='Guard')
def clean(x,fs=200.,method='Guard'):
    """Offline, preprocessed 200 Hz EEG. d['audit'] includes accepted and deferred events."""
    if method!='Guard':return controlled_clean(x,fs,method=method)
    x=np.asarray(x,dtype=float)
    y,d=controlled_clean(x,fs,method='A0')
    from features import measure
    from selective import decide
    return blend_guard(x,y,d,decide(measure(x,d)))
def variants(x,check=False):
    m=original(x,check=check)
    m['Guard']=blend_guard(x,*m['A0'],m['Full'][1]['audit'])
    if check:assert np.array_equal(m['Guard'][0],clean(x)[0])
    return m
