from design import *
from protected_events import GROUPS,variants
from concurrent.futures import ProcessPoolExecutor
import time
def write(name,rows):
    f=OUT/(name+'.csv')
    with f.open('w',newline='',encoding='utf-8') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(name,len(rows),flush=True)
def main_case(ix):
    sel=setup(ix)[-1]
    table=[];audit=[]
    for tag,s,x,ps in design(ix):
        m=variants(x,check=ix==0)
        for r in m['Full'][1]['audit']:
            p=r['peak'];h=any(abs(p-u)<=20 for u in ps)
            sl=slice(r['start']+1,r['end']-1)
            c=x[sl]-m['A0'][0][sl];orig=x[sl]-s[sl]
            audit.append(dict(**tag,**r,inj=int(h),primary=int(bool(ps) and abs(p-3000)<=20),
                oracle=(c@orig)/max(c@c,1.e-14),energy=c@c,improve=2*(c@orig)-c@c))
        v=tag['sigma']
        g=support(N,m['A0'][1])
        off=np.ones(N,bool)
        for p in ps:off[p-120:p+121]=False
        assert off.any()
        center=slice(2980,3021);allcore=np.zeros(N,bool)
        for p in ps:allcore[p-20:p+21]=True
        err0=rms(x-s);baseline=rms(s)
        for k in ['Raw']+GROUPS:
            if k=='Raw':
                z=x;d=dict(events=[],detected_count=0,qualified_count=0,template_active=False,write_intervals=[])
            else:z,d=m[k]
            e=z-s;diff=z-x
            peaks=[t['peak'] for t in d['events']]
            matches=[any(abs(t-p)<=20 for t in peaks) for p in ps]
            inside=np.mean(abs(diff)>1e-7)
            hit=int(matches[0]) if ps and k!='Raw' else None
            table.append(dict(**tag,method=k,template=int(d['template_active']),qualified=d['qualified_count'],accepted=len(peaks),
                detected=d['detected_count'],p2=sum(a['source']=='pass2' for a in d['events']),hit=hit,
                matched=sum(matches) if k!='Raw' else None,unmatched=len(peaks)-sum(matches) if k!='Raw' else None,
                changed=int(np.any(z!=x)),pct=100*inside,beyond_A0=int(np.sum((diff!=0)&~g)),
                rrmse=rms(e)/baseline,center=rms(e[center]) if ps else None,low=rms(band(e,.5,8.)[center]) if ps else None,
                all_peaks=rms(e[allcore]) if ps else None,off=rms(diff[off]),off_rmse=rms(e[off]),
                center_sigma=rms(e[center])/v if ps else None,off_sigma=rms(diff[off])/v,
                snr_gain=10*np.log10(np.var(x-s)/max(1e-20,np.var(e))) if ps else None,
                vs_A0=rms(z-m['A0'][0]),different=int(np.max(abs(z-m['A0'][0]))>1e-7),
                rms_12_40=rms(band(e,12.,40.)),output_sha=sha(z)))
        assert tag['signature']==sha(x)
    return table,sel,audit
def run():
    start=time.monotonic();allrows=[];designs=[];audit=[]
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','7'))) as ex:
        for i,(t,w,au) in enumerate(ex.map(main_case,range(65)),1):
            allrows.extend(t);designs.extend(w);audit.extend(au)
            if i%5==0 or i==1:print('Completed pairs',i,'at',round(time.monotonic()-start,2),'s',flush=True)
    assert len(allrows)==65*36*(len(GROUPS)+1) and len(designs)==65*22
    write('audit_inject',audit);write('trains',designs);write('injections',allrows)
if __name__=='__main__':run()
