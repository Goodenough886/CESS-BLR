from auxiliary import *
from run_inject import write
from video_input import arrange
from concurrent.futures import ProcessPoolExecutor
from cess_blr.strict_local import overlap_add_clean
def erp_one(i):
    x,e,ons,t=load_erp(i)
    ix=ons[:,None]+np.arange(-40,161)
    low=np.ptp(e[ix],axis=1)<100.
    lt,ht,ls,hs=low&t,~low&t,low&~t,~low&~t
    if lt.sum()<5 or ht.sum()<5 or ls.sum()<15:return []
    assert np.min(abs(ons[lt,None]-ons[ht]))>200 and hs.sum()>=15
    rows=[]
    for ch in ['Fz','Pz']:
        trace=x[ch];before=epochs(trace,ix);ref=before[lt].mean(0)
        memo={}
        for k in ['Raw']+GROUPS:
            def fn(block,fs):
                key=sha(block)
                if key not in memo:memo[key]=variants(block)
                return memo[key][k]
            out=trace if k=='Raw' else overlap_add_clean(trace,FS,window_s=30.,overlap_s=4.,fn=fn)
            after=epochs(out,ix)
            err=after[ht].mean(0)-ref
            diff=err-after[hs].mean(0)+before[ls].mean(0)
            rows.append(dict(unit=i,channel=ch,method=k,nt_low=lt.sum(),nt_high=ht.sum(),windows=len(memo),target=rms(err),
                low_change=rms(after[low]-before[low]),p3_abs=abs(diff[100:161].mean()),diff_err=rms(diff),pct=100*np.mean(abs(out-trace)>1e-7)))
    return rows
def video_one(file):
    m,labels,tiles=arrange(file)
    clean=[(t,x) for t,x in tiles if t['mode']=='clean']
    gt=[b for b in labels if b['reason']=='valid' and any(t['lo']<=b['peak']<t['hi'] for t,x in clean)]
    times=np.array([b['peak'] for b in gt])
    soft=np.array([b['code']==2 for b in gt])
    arr=[(t,x,variants(x)) for t,x in clean]
    rows=[]
    for k in GROUPS:
        pp=[];cnt=changed=power=duration=ext=0
        for t,x,v in arr:
            y,d=v[k]
            pp.extend([a['peak']+t['start'] for a in d['events'] if t['lo']<=a['peak']+t['start']<t['hi']])
            ids=np.arange(t['lo'],t['hi']);delta=(y-x)[ids-t['start']]
            mask=np.ones(len(ids),bool)
            for b in labels:
                if b['reason']=='valid':mask&=abs(ids-b['peak'])>120
            ext+=int(np.any((y!=x)&~support(len(x),v['A0'][1])))
            duration+=len(ids);cnt+=mask.sum();changed+=(abs(delta[mask])>1e-7).sum();power+=np.sum(delta[mask]**2)
        hit=match(times,np.asarray(sorted(pp),int),20)
        rows.append(dict(session=m['session'],cohort='Guided' if m['group']=='IO' else 'Natural',subject=m['subject'],method=k,
            labels=len(gt),pred=len(pp),tp=len(hit),unmatched=len(pp)-len(hit),soft=soft.sum(),soft_tp=sum(soft[i] for i in hit),
            off_samples=cnt,off_changed=changed,off_energy=power,tiles=len(clean),seconds=duration/FS,extended_windows=ext))
    return rows
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    root=Path(os.environ['BLINK_DATA'])
    if (root/'EEG-EyeBlinks').is_dir():root=root/'EEG-EyeBlinks'
    paths=[p for g in ['VV','VR','IO'] for p in sorted((root/('EEG-'+g)).glob('*_data.csv'))]
    assert len(paths)==46
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as ex:
        v=[row for group in ex.map(video_one,paths) for row in group];assert len(v)==46*len(GROUPS)
        write('video',v)
        e=[row for group in ex.map(erp_one,range(1,41)) for row in group];assert len(e)==22*2*(1+len(GROUPS))
        write('erp',e)
if __name__=='__main__':run()
