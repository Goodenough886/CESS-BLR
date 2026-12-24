"""Verify the outputs and re-compute paired file-ID comparisons from CSV files."""
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
OUT=HERE/'extra'
cols=['tp','pred','labels','unmatched','off_energy','off_samples','attn_sum']
def read(p):return pd.read_csv(p,float_precision='round_trip')
def enrich(t):
    return t.assign(F1=2*t.tp/(t.pred+t.labels),recall=t.tp/t.labels,precision=t.tp/t.pred,
                    off_rms=np.sqrt(t.off_energy/t.off_samples),attenuation=t.attn_sum/t.labels)
def pooled(t,keys):return enrich(t.groupby(keys,as_index=False)[cols].sum())
def run():
    a=read(OUT/'sessions.csv')
    b=read(OUT/'pairs_6sigma.csv')
    if (HERE/'out'/'injections.csv').exists():
        prev=read(HERE/'out'/'injections.csv').query("count==1 and ratio==6 and method in ['Guard','A0','NoP2']")
        keys=['signature','method','output_sha']
        assert len(prev.merge(b,on=keys,validate='1:1'))==390
        prev=read(HERE/'out'/'video.csv').query("method in ['Guard','A0','NoP2']")
        keys=['channel','session','method']
        old=prev.set_index(keys)[cols].sort_index()
        new=a.query("ms==100 & method in ['Guard','A0','NoP2']").set_index(keys)[cols].sort_index()
        assert len(new)==276 and new.index.equals(old.index)
        assert np.allclose(old,new,atol=1e-8,rtol=1e-12)
        print('Matched original archive for 390 outputs and 276 session-channel-method rows.')
    x=a[a.task!='IO'].copy()
    x.task='Natural'
    allrows=pd.concat([a,x],ignore_index=True)
    sums=pooled(allrows,['channel','task','ms','method'])
    sums.to_csv(OUT/'pooled.csv',index=False)
    ids=pooled(allrows[allrows.ms==100],['channel','task','subject','method'])
    ids.to_csv(OUT/'id.csv',index=False)
    eff=[]
    for (ch,task),q in ids.groupby(['channel','task']):
        w=q.set_index(['method','subject']).sort_index()
        def get(k):return w.loc[k]
        n=len(get('Guard'));idx=np.random.default_rng(1981).integers(n,size=(10000,n))
        for ref in ['A0','NoP2','SeedOnly','Hard']:
            for metric in ['F1','off_rms','attenuation']:
                def val(arr):
                    if metric=='F1':return 2*arr[...,0]/(arr[...,1]+arr[...,2])
                    if metric=='off_rms':return np.sqrt(arr[...,4]/arr[...,5])
                    return arr[...,6]/arr[...,2]
                def extract(k):
                    a=get(k)[cols].to_numpy()
                    return a.sum(0),a
                s,g=extract('Guard');t,f=extract(ref)
                d=val(g)-val(f)
                boot=val(g[idx].sum(axis=1))-val(f[idx].sum(axis=1))
                lo,hi=np.quantile(boot,[.025,.975])
                loo=val(s-g)-val(t-f)
                eff.append(dict(channel=ch,task=task,contrast='Guard-'+ref,metric=metric,n=n,
                    delta=val(s)-val(t),lo=lo,hi=hi,id_lower=(d<-1.e-12).sum(),id_equal=(abs(d)<=1.e-12).sum(),
                    id_higher=(d>1.e-12).sum(),drop1_min=loo.min(),drop1_max=loo.max()))
    pd.DataFrame(eff).to_csv(OUT/'paired_contrasts.csv',index=False)
    g=b.groupby(['src','method'],as_index=False).agg(n=('hit','size'),hit=('hit','sum'),extra=('extra','sum'),
        rrmse=('rrmse','mean'),low=('low','mean'),off=('off','mean'),worse=('worse','sum'))
    g.to_csv(OUT/'six_sigma_summary.csv',index=False)
    print('Verified summary sizes',len(sums),len(ids),len(eff),len(g))
if __name__=='__main__':run()
