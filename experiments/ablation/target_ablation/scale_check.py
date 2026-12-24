"""Exploratory diagnostic after observing MAD inflation. D1 reuses a masked estimate once.
No clean background, timing or video annotations enter inference. D1 is separate from A0-A9.
"""
from real import *
from types import FunctionType
from cess_blr.detect import background
def localcopy(f,**kw):
    # Copy globals by value for this call. No patch to the reference package.
    return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)
def scale_cases(x):
    y0,d0=strict_local_clean(x,FS)
    post=d0['sigma_bg_lf']
    def second(lp,cfg,floor=None):
        center,_=background(lp,cfg,floor)
        return center,max(post,floor or 0.)
    get=localcopy(detect,background=second)
    solve=localcopy(process_epoch,detect=get)
    alt=apply_profile(x,FS,solve(x,C),P)
    assert alt[1]['detection']['sigma_bg']==post or post==0
    return {'A0':(y0,d0),'D1':alt}
video_extra=localcopy(video_one,variants=scale_cases,GROUPS=['A0','D1'])
def trace(ix):
    rows=[]
    for tag,s,x,ps in design(ix):
        a=scale_cases(x)
        off=np.ones(len(x),bool)
        for t in ps:off[t-120:t+121]=False
        for k,(y,d) in a.items():
            e=d['events']
            hits=sum(any(abs(q['peak']-t)<=20 for q in e) for t in ps)
            center=[q for q in e if abs(q['peak']-3000)<=20] if ps else []
            rows.append(dict(**tag,method=k,first=int(bool(center) and center[0]['source']=='pass1'),
                second=int(bool(center) and center[0]['source']=='pass2'),hits=hits,unmatched=len(e)-hits,hit=int(bool(center)) if ps else None,
                threshold=d['detection']['amplitude_threshold']/tag['sigma'],sd=d['detection']['sigma_bg']/tag['sigma'],
                low=rms(band(y-s,.5,8)[2980:3021]) if ps else None,rrmse=rms(y-s)/rms(s),off=rms((y-x)[off]),
                changed=int(np.any(x!=y)),output_sha=sha(y)))
    return rows
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    root=Path(os.environ['BLINK_DATA'])
    if (root/'EEG-EyeBlinks').is_dir():root=root/'EEG-EyeBlinks'
    paths=[p for g in ['VV','VR','IO'] for p in sorted((root/('EEG-'+g)).glob('*_data.csv'))]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as ex:
        vid=[row for group in ex.map(run_vid,paths) for row in group]
        assert len(vid)==92
        write('scale_video',vid)
        inp=[row for group in ex.map(trace,range(65)) for row in group]
        assert len(inp)==4680
        write('scale_diag',inp)
def run_vid(path):
    return video_extra(path)
if __name__=='__main__':run()
