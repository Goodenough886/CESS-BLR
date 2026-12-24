"""Finite differences of the complete, redetected pipeline at a known P3 waveform."""
from auxiliary import *
from protected_events import GROUPS,variants
from run_inject import write
from concurrent.futures import ProcessPoolExecutor
def probe_signal():
    pulses=[u for i in range(9,17) if (u:=p3_piece(i)) is not None]
    assert len(pulses)==6
    h=np.zeros(N);h[2940:3061]=np.mean(pulses,axis=0)
    return band(h)
def one(job):
    ix,h=job;core=slice(2980,3021);u=h[core]
    result=[]
    for tag,s,x,ps in design(ix):
        if tag['src']!='R02' or tag['count'] not in (1,5):continue
        plus=variants(x+h);minus=variants(x-h)
        for k in GROUPS:
            yp,dp=plus[k];ym,dm=minus[k]
            def hit(d):return int(any(abs(t['peak']-3000)<=20 for t in d['events']))
            delta=.5*(yp-ym)[core]
            result.append(dict(**tag,method=k,gain=(delta@u)/(u@u),probe_err=rms(delta-u),probe_rms=rms(u),
              paired_err=np.sqrt(.5*(rms((yp-s-h)[core])**2+rms((ym-s+h)[core])**2)),
              hit_up=hit(dp),hit_down=hit(dm)))
    return result
def run():
    h=probe_signal(); OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as pool:
        r=[a for block in pool.map(one,[(i,h) for i in range(65)]) for a in block]
    assert len(r)==65*9*len(GROUPS)
    write('probe',r)
if __name__=='__main__':run()
