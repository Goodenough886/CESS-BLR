"""No population weights are fitted. All constants fixed in development.
Scores rank candidates, they are not posterior probabilities.
"""
from math import sqrt
def ramp(x,l,h):
    return max(0.,min(1.,(x-l)/(h-l)))
def assess(f):
    a=.60*ramp(f['loc'],3,8)+.40*ramp(f['z'],3,8)
    b=.60*(1-ramp(f['slope'],.12,.60))+.40*(1-ramp(f['noise'],1.,1.8))
    w=ramp(f['width'],45,85)*(1-ramp(f['width'],185,270))
    m=.60*ramp(f['gauss'],.81,.98)+.40*ramp(sqrt(f['rise']*f['fall']),.65,.97)
    v=f['votes'];t=ramp(f['loo'],.68,.94) if f['refs'] else .5
    agreement=.60*t+.40*min(1.,v/3) if f['refs'] else .5
    q=.30*a+.20*b+.15*w+.20*m+.15*agreement
    if f['edge']:q*=.70
    route='keep'
    if f['pass2']:
        if v<2 or f['loo']<.76:route='weak_consensus'
        elif q<.58:route='low_rescue_score'
    elif q<.43:route='low_seed_score'
    g=.25+.75*ramp(q,.43,.80)
    if f['pass2']:g=min(g,.85)
    return dict(amplitude=a,baseline=b,temporal=w,shape_score=m,consensus=agreement,score=q,decision=route,gain_if_kept=g,
                factor=g if route=='keep' else 0.)
