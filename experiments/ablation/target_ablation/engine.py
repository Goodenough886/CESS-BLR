"""Controlled changes to the frozen strict-local block. No thresholds or input records are fitted."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[env]='1'
from dataclasses import replace
import numpy as np
from cess_blr.core import process_epoch,_predictor
from cess_blr.detect import detect,location_scale,lowpass
from cess_blr.subspace import references,aligned,regressors,_basis
from cess_blr.estimate import project,estimate
from cess_blr.optimized import optimized_config
from cess_blr.strict_local import apply_profile,strict_local_profile,strict_local_clean,unbounded_slow_ablation_profile
from cess_blr.refine import intervals
FS=200
C=optimized_config(FS)
P=strict_local_profile()
E=unbounded_slow_ablation_profile()
GROUPS=['A'+str(i) for i in range(10)]+['C1','C2','C8']
def support(n,d):
    ok=np.zeros(n,bool)
    for a,b in d['write_intervals']:ok[a:b]=True
    return ok
def plain(x,c=C,p=P):
    return apply_profile(x,FS,process_epoch(x,c),p)
def anchored(seg,r,sigma,mu,gain,pred,mode):
    """Use A0's numeric ridge penalty and gain. A5 removes only fit/projection band limits."""
    d=lowpass(seg,FS,C.fit_lowpass_hz)
    v=lowpass(np.column_stack([seg,r]),FS,None if mode=='A5' else C.fit_lowpass_hz)
    m=r.shape[1]
    g=np.column_stack([v[:,1:],np.ones(len(seg)),np.linspace(-1.,1.,len(seg))])
    mat=g.T@g
    ix=np.arange(m)
    mat[ix,ix]+=mu
    co=np.linalg.solve(mat,g.T@v[:,0]) if mu>0 else np.linalg.lstsq(g,v[:,0],rcond=None)[0]
    art=r@co[:m]
    if pred is not None:art-=C.flank_prediction*pred
    cfg=replace(C,correction_lowpass_hz=None) if mode=='A5' else C
    correction=project(art*gain,cfg,sigma)
    return correction,bool(2*d@correction>correction@correction)

def variants(x,check=False):
    assert x.ndim==1 and x.dtype==np.float64 and len(x)>3*FS and np.isfinite(x).all()
    cand,diag=detect(x,C); y=diag['centered']
    refs=references(x,cand,C);active=len(refs)>=C.template_min_events
    rows=aligned(refs,C) if active else None
    all_t=_basis(rows,C.template_rank)[0] if active else None
    sig=diag['sigma_bg']
    valid=np.ones(len(x),bool);bg=valid.copy()
    for ref in refs:
        e=ref.event;valid[e.start:e.end]=False
        bg[max(0,e.start-20):e.end+20]=False
    if refs and bg.sum()>=0.25*FS:sig=location_scale(y[bg],0)[1]
    pred=_predictor(y,valid,sig,FS) if refs else None
    names=['A0','A1','A2','A3','A4','A5','A6','A7','C1','C2']
    yy={k:x.copy() for k in names}
    ev={k:[] for k in names}
    for i,ref in enumerate(refs):
        e=ref.event;a=e.start;b=e.end;seg=x[a:b]-diag['center']
        r,info=regressors(ref,rows,i,C)
        pr=pred(a,b) if pred is not None else None
        cr=e.peak_z/np.sqrt(2*np.log(len(x)))
        def fit(mat=r,fl=pr,fb=not active,config=C):
            z,u=estimate(seg,mat,sig,fb,config,predicted=fl,crest_ratio=cr)
            return z,bool(u['accepted']),u
        z,ok,u=fit()
        res={'A0':(z,ok),'A7':(z,True),'A3':fit(fl=None)[:2],
             'A6':fit(config=replace(C,local_noise_scale=0.))[:2]}
        def alt(mat,mode,fl=pr):
            return anchored(seg,mat,sig,u['mu'],u['gain'],fl,mode)
        res['A5']=alt(r,'A5')
        if active:
            assert r.shape[1]==3 and u['gain']==1.
            # Drop shared template and its derivative only. Keep A0's normalized local column.
            self_only=r[:,2:].copy()
            res['A1']=alt(self_only,'A1')
            res['A4']=alt(self_only,'A4',None)
            both,_=regressors(ref,rows,i,C,template=all_t)
            res['A2']=alt(both,'A2')
            local,_=regressors(ref,None,i,C)
            res['C1']=alt(local,'C1')
            res['C2']=fit(mat=local,fb=True)[:2]
        else:
            for k in ['A1','A2','C1','C2']:res[k]=res['A0']
            res['A4']=res['A3']
        if check:
            c0,o0=alt(r,'A0')
            assert ok==o0 and np.allclose(z,c0,atol=1e-9,rtol=1e-10)
        for k,(value,accepted) in res.items():
            if accepted:
                yy[k][a+1:b-1]=x[a+1:b-1]-value[1:-1]
                ev[k].append(dict(vars(e)))
    result={}
    for k in names:
        d=dict(events=ev[k],processed_count=len(ev[k]),detected_count=len(cand),qualified_count=len(refs),sigma_bg_lf=sig,template_active=bool(active and k not in ('A1','A4','C1','C2')))
        if k=='A0':base=(yy[k],d)
        result[k]=apply_profile(x,FS,(yy[k],d),P)
    result['A8']=apply_profile(x,FS,base,E)
    gate=support(len(x),result['A0'][1])
    # C8 clips the exact same slow-component output to A0's write support.
    result['C8']=(np.where(gate,result['A8'][0],x),result['A0'][1])
    result['A9']=plain(x,replace(C,second_pass=False))
    upstream=strict_local_clean(x,FS)
    assert np.array_equal(result['A0'][0],upstream[0]) and result['A0'][1]['write_intervals']==upstream[1]['write_intervals']
    assert [e['peak'] for e in ev['A0']]==[e['peak'] for e in upstream[1]['events']]
    if check:
        for k,c,p in [('A3',replace(C,flank_prediction=0.),P),('A6',replace(C,local_noise_scale=0.),P),('A7',replace(C,guard=False),P),('A8',C,E),('C2',replace(C,cross_event=False),P)]:
            assert np.array_equal(result[k][0],plain(x,c,p)[0]),k
    for k,(a,b) in result.items():
        assert np.isfinite(a).all() and np.array_equal(a[~support(len(x),b)],x[~support(len(x),b)]),k
    return result
