"""Post-hoc checks without changing event generation or any thresholds.
Run in the directory containing the original event-controller package.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, pandas as pd
from auxiliary import match, design, rms, band, sha
from protected_events import clean,blend_guard
from features import measure
from selective import decide
from video_input import arrange
HERE=Path(__file__).resolve().parent
OUT=HERE/'extra'
ORDER=['A0','NoP2','SeedFull','SeedOnly','Hard','Guard']
def controls(x):
    y,d=clean(x,method='A0')
    v,info=blend_guard(x,y,d,decide(measure(x,d)))
    z,off=clean(x,method='NoP2')
    results={'A0':(y,d['events']),'Guard':(v,info['events']),'NoP2':(z,off['events'])}
    for name in ['SeedFull','SeedOnly','Hard']:
        q=x.copy();events=[]
        for e in info['events']:
            if name!='Hard' and e['source']=='pass2':continue
            sl=slice(e['start']+1,e['end']-1)
            q[sl]=v[sl] if name=='SeedOnly' else y[sl]
            events.append(e)
        results[name]=(q,events)
    assert np.all(np.abs(v-x)<=np.abs(y-x)+1.e-10)
    return results
def video(job):
    path,ch=job
    m,all_labels,tiles=arrange(path,ch)
    pairs=[(t,x) for t,x in tiles if t['mode']=='clean']
    valid=[b['peak'] for b in all_labels if b['reason']=='valid']
    labels=np.array([b for b in valid if any(t['lo']<=b<t['hi'] for t,x in pairs)],int)
    stats={k:dict(p=[],energy=0.,atten=0.) for k in ORDER}
    count=0
    for t,x in pairs:
        base=t['start'];lo=t['lo'];hi=t['hi']
        ix=np.arange(lo,hi)
        mask=np.ones(len(ix),bool)
        for b in valid:mask&=abs(ix-b)>120
        ids=ix[mask]-base;count+=len(ids)
        epochs=[slice(max(0,b-base-40),b-base+41) for b in labels if lo<=b<hi]
        for k,(y,ev) in controls(x).items():
            s=stats[k]
            s['p'] += [e['peak']+base for e in ev if lo<=e['peak']+base<hi]
            s['energy']+=np.sum((y[ids]-x[ids])**2)
            s['atten']+=sum(1-np.ptp(y[sl])/max(1e-10,np.ptp(x[sl])) for sl in epochs)
    rows=[]
    for k in ORDER:
        s=stats[k];p=np.array(sorted(s['p']),int)
        for ms in [50,100,150,200]:
            tp=len(match(labels,p,ms//5))
            rows.append(dict(channel=ch,task=m['group'],session=m['session'],subject=m['subject'],ms=ms,method=k,
                labels=len(labels),pred=len(p),tp=tp,unmatched=len(p)-tp,off_energy=s['energy'],off_samples=count,attn_sum=s['atten']))
    return rows
def injection(ix):
    rows=[]
    for meta,s,x,ps in design(ix):
        if meta['count']!=1 or meta['ratio']!=6:continue
        mid=slice(2980,3021);u=np.abs(np.arange(len(x))-3000)>120
        for k,(y,ev) in controls(x).items():
            hit=int(any(abs(e['peak']-3000)<=20 for e in ev))
            rows.append(dict(src=meta['src'],bg=meta['bg'],donor=meta['donor'],method=k,hit=hit,
                extra=len(ev)-hit,rrmse=rms(y-s)/rms(s),low=rms(band(y-s,.5,8)[mid]),off=rms((y-x)[u]),
                worse=int(rms(y-s)/rms(s)>rms(x-s)/rms(s)+1e-10),signature=sha(x),output_sha=sha(y)))
    return rows
def run():
    root=Path(os.environ['BLINK_DATA'])
    if (root/'EEG-EyeBlinks').is_dir():root=root/'EEG-EyeBlinks'
    paths=[p for g in ['VV','VR','IO'] for p in sorted((root/('EEG-'+g)).glob('*_data.csv'))]
    assert len(paths)==46
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as ex:
        q=pd.DataFrame([r for a in ex.map(video,[(p,j) for p in paths for j in [1,2]]) for r in a])
        assert len(q)==46*2*len(ORDER)*4
        q.to_csv(OUT/'sessions.csv',index=False)
        print('session rows',len(q),flush=True)
        t=pd.DataFrame([r for a in ex.map(injection,range(65)) for r in a])
        assert len(t)==130*len(ORDER)
        t.to_csv(OUT/'pairs_6sigma.csv',index=False)
        print('pair rows',len(t),flush=True)
if __name__=='__main__':run()
