"""Recompute all summary tables without raw recordings. Exact Pratt test, paired by donor."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
R=Path(os.environ.get('ABL_OUT',HERE/'out'))
def rd(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def wr(a,name):a.to_csv(R/(name+'.csv'),index=False)
def holm(p):
    order=np.argsort(p)
    y=np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1))
    return np.minimum(1.,y[order.argsort()])
def exact(x):
    x=np.asarray(x)
    assert len(x)<=24 and np.isfinite(x).all()
    ranks=np.rint(2*rankdata(abs(x))).astype(int)
    t=int(ranks[x>0].sum())
    a=np.array([1],dtype=np.int64)
    for w in ranks[x!=0]:a=np.pad(a,(w,0))+np.pad(a,(0,w))
    assert a.sum()==2**sum(x!=0)
    return min(1.,2*a[:1+min(t,len(a)-1-t)].sum()/a.sum())
def metrics(x):
    x=np.array(x,dtype=float);x[np.abs(x)<1e-12]=0
    b=np.random.default_rng(20261219).integers(0,len(x),(10000,len(x)))
    l,h=np.quantile(x[b].mean(1),[.025,.975])
    return dict(n=len(x),delta=x.mean(),lo=l,hi=h,median=np.median(x),less=(x<0).sum(),same=(x==0).sum(),more=(x>0).sum(),p=exact(x))
def analyze():
    x=rd('injections');tr=rd('trains')
    assert len(x)==32760 and len(tr)==1430
    assert x.groupby(['src','bg','ratio','count','shape']).signature.nunique().eq(1).all()
    assert x.groupby('signature').size().eq(14).all()
    assert (tr.groupby(['bg','shape']).support_pos.nunique()==11).all()
    assert (tr.support_pos!=tr.center_pos).all()
    j=rd('detector').merge(x.query("method=='A0'")[['signature','output_sha','hit']],on=['signature','output_sha'],validate='1:1')
    assert len(j)==2340 and np.array_equal(j.hit.fillna(0),j.center_first+j.center_second)
    v=j.groupby(['src','ratio','count'],as_index=False).agg(n=('bg','size'),median_scale=('sd_ratio','median'),
        median_masked_scale=('final_sd_ratio','median'),threshold=('amp_ratio','median'),first=('center_first','sum'),second=('center_second','sum'))
    wr(v,'trace')
    cols='center low rrmse off hit template qualified accepted detected p2 matched unmatched changed pct beyond_A0 all_peaks off_rmse center_sigma off_sigma snr_gain vs_A0 different rms_12_40'.split()
    def avg(a,keys):return a.groupby(keys,as_index=False)[cols].mean()
    wr(avg(x,['src','ratio','count','shape','method']),'strata')
    b=avg(x,['src','ratio','count','bg','donor','method'])
    wr(avg(b,['src','ratio','count','method']),'by_count')
    s=b.query("ratio==6")
    z=avg(s,['src','donor','bg','method'])
    wr(avg(z,['src','method']),'pair_means')
    d=avg(z,['src','donor','method'])
    wr(d,'donors')
    wr(avg(d,['src','method']),'donor_means')
    a=d.query("src=='R02'")
    assert len(a)==24*14 and a.groupby('donor').size().eq(14).all()
    rows=[]
    for m in ['rrmse','low','off']:
        M=a.pivot(index='donor',columns='method',values=m)
        for k in ['A'+str(i) for i in range(1,10)]+['interaction']:
            diff=M.A0-M[k] if k!='interaction' else M.A0-M.A1-M.A3+M.A4
            rows.append(dict(endpoint=m,contrast=k,**metrics(diff)))
    df=pd.DataFrame(rows);df['p30']=holm(df.p)
    wr(df,'tests')
    # Counts and activation use the unmodified A0 block for subgroup membership.
    hh=x[x.method=='A0'][['signature','hit','template','output_sha']].rename(columns={'hit':'ref_hit','template':'ref_pool','output_sha':'ref_sha'})
    one=x.merge(hh,on='signature',validate='m:1')
    one['exact_diff']=(one.output_sha!=one.ref_sha).astype(int)
    one['any_extra']=(one.beyond_A0>0).astype(int)
    wr(one.groupby(['method','src'],as_index=False)[['different','exact_diff','any_extra','changed']].sum(),'activity')
    one=one.query("ratio==6 and count>=2")
    wr(avg(one,['method','src','shape','ref_pool']),'conditional')
    wr(avg(one,['method','src','shape']),'similarity')
    test_probe(hh,x)
    e=rd('erp')
    assert len(e)==22*2*14
    assert (e[e.method=='A0'].groupby('channel').nt_low.sum()==447).all()
    assert (e[e.method=='A0'].groupby('channel').nt_high.sum()==433).all()
    wr(e.groupby(['channel','method'],as_index=False)[['target','low_change','p3_abs','diff_err','pct']].mean(),'erp_means')
    v=rd('video');assert len(v)==46*13
    w=v.groupby(['cohort','method'],as_index=False).sum(numeric_only=True)
    w['recall']=w.tp/w.labels;w['precision']=w.tp/w.pred
    w['f1']=2*w.tp/(w.pred+w.labels);w['off_pct']=100*w.off_changed/w.off_samples;w['off_rms']=np.sqrt(w.off_energy/w.off_samples)
    w['soft_recall']=w.soft_tp/w.soft
    assert w[w.method=='A0'].labels.sum()==1924 and w[w.method=='A0'].tiles.sum()==253
    wr(w.drop(columns=['subject']),'video_means')
    extra=rd('scale_diag')
    assert len(extra)==4680
    keys=['signature','output_sha']
    assert len(extra.query("method=='A0'").merge(x.query("method=='A0'")[keys],on=keys,validate='1:1'))==2340
    agg=extra.groupby(['src','ratio','count','method'],as_index=False).agg(n=('bg','size'),hit=('hit','sum'),first=('first','sum'),
        second=('second','sum'),unmatched=('unmatched','sum'),sd=('sd','median'),threshold=('threshold','median'),low=('low','mean'),
        rrmse=('rrmse','mean'),off=('off','mean'),changed=('changed','sum'))
    wr(agg,'scale_summary')
    sx=rd('scale_video')
    pd.testing.assert_frame_equal(sx.query("method=='A0'").reset_index(drop=True),v.query("method=='A0'").reset_index(drop=True))
    sy=sx.groupby(['cohort','method'],as_index=False).sum(numeric_only=True).drop(columns=['subject'])
    sy['precision']=sy.tp/sy.pred;sy['recall']=sy.tp/sy.labels;sy['f1']=2*sy.tp/(sy.pred+sy.labels)
    sy['off_pct']=100*sy.off_changed/sy.off_samples;sy['off_rms']=np.sqrt(sy.off_energy/sy.off_samples)
    wr(sy,'scale_video_means')
    print(df[df.p30<.05][['endpoint','contrast','delta','lo','hi','p30']].round(6).to_string(index=False))
def test_probe(hh,x):
    u=rd('probe').merge(hh,on='signature',validate='m:1')
    assert len(u)==7605
    u=u.merge(x[['signature','method','hit']],on=['signature','method'],validate='1:1')
    rows=[]
    for (k,s,n,m),z in u.groupby(['ratio','shape','count','method']):
        common=z[z.ref_hit==1]
        hits=z[z.hit==1]
        stable=common[(common.hit_up==1)&(common.hit_down==1)]
        rows.append(dict(ratio=k,shape=s,count=n,method=m,all_n=len(z),ref_hits=len(common),hits=len(hits),stable=len(stable),
            median_all=z.gain.median(),median_ref=common.gain.median(),median_hit=hits.gain.median(),median_stable=stable.gain.median(),
            median_probe_error_ref=common.probe_err.median(),paired_err=z.paired_err.mean(),mean_abs_gain_error_ref=abs(common.gain-1).mean()))
    wr(pd.DataFrame(rows),'probe_means')
    res=[]
    for (k,n,m),z in u.groupby(['ratio','count','method']):
        h=z[z.ref_hit==1]
        res.append(dict(ratio=k,count=n,method=m,ref_n=len(h),n=len(z),median_gain=h.gain.median(),median_probe_error=h.probe_err.median(),median_abs_gain_error=abs(h.gain-1).median()))
    wr(pd.DataFrame(res),'probe_pooled')
if __name__=='__main__':analyze()
