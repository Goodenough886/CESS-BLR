"""Summaries reproducible from the supplied tables without raw EEG."""
from stats import *
import hashlib,json
def verify():
    for version in ('policy','v2'):
        locks=json.loads((HERE/(version+'_lock.json')).read_text())['files']
        for f,h in locks.items():
            p=HERE/('v1_controller.py' if f=='controller.py' and version=='policy' else 'v2_'+f if f in ('real.py','transfer.py') else f)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    for name,n in [('injections',23400),('transfer',7000),('video',828),('audit_video',None),('erp',440),('probe',5265)]:
        if n:assert len(rd(name))==n,name
def synth():
    x=rd('injections')
    assert x.groupby('signature').size().eq(10).all()
    assert x.query("method in ['Gate','Full','V2Gate','V2','Guard','Gain','P2Only']").beyond_A0.sum()==0
    t=x[x.method=='Raw'].set_index('signature').rrmse
    x['harm']=(x.rrmse>x.signature.map(t)+1.e-10).astype(int)
    x['low_sd']=x.low/x.sigma
    match=x.query("method=='A0' & src=='R02' & ratio==6 & count==1 & hit==1 & unmatched>0")
    assert len(match)==24
    def pool(df,keys):
        return df.groupby(keys+['method'],as_index=False).agg(n=('rrmse','size'),hit=('hit','sum'),extra=('unmatched','sum'),harm=('harm','sum'),changed=('changed','sum'),off=('off','mean'),off_sd=('off_sigma','mean'),rrmse=('rrmse','mean'),center=('center','mean'),low=('low','mean'),low_sd=('low_sd','mean'))
    wr(pool(x,['src','count','ratio']),'by_group')
    wr(pool(x[x.signature.isin(match.signature)],['src']),'extra24')
    q=x.query("src=='R02' and count==1 and ratio==6")
    wr(q[['bg','donor','method','hit','unmatched','harm','rrmse','center','low','off','signature']],'key65')
    v=q.groupby(['donor','method'])[['rrmse','off','low']].mean()
    tests=[]
    for model in ['Full','V2','Guard','Gate','V2Gate','NoP2']:
        for k in ['rrmse','off','low']:
            b=v[k].unstack()
            tests.append(dict(model=model,metric=k,ref=b.A0.mean(),new=b[model].mean(),**metrics(b[model]-b.A0)))
    df=pd.DataFrame(tests)
    df.loc[:2,'holm_primary']=holm(df.p.values[:3])
    wr(df,'paired')
    t=rd('transfer')
    assert t.groupby('signature').size().eq(10).all()
    t['harm']=(t.rrmse>t.signature.map(t[t.method=='Raw'].set_index('signature').rrmse)+1e-10).astype(int)
    df=t.groupby(['src','count','ratio','method'],as_index=False).agg(n=('rrmse','size'),hit=('hit','sum'),extra=('extra','sum'),harm=('harm','sum'),changed=('changed','sum'),off_sd=('off_sd','mean'),rrmse=('rrmse','mean'),low_sd=('low_sd','mean'))
    wr(df,'generalization')
    a=rd('audit_inject')
    assert len(a)==x[x.method=='A0'].accepted.sum()
    assert a.inj.sum()==x[x.method=='A0'].matched.sum()
    for method,col in [('Full','factor'),('V2','gain2'),('Guard','guard_gain')]:
        y=x[x.method==method]
        assert (a[col]>0).sum()==y.accepted.sum()
    s=a[a.pass2==1].groupby(['src','ratio','count'],as_index=False).agg(proposed=('inj','size'),correct=('inj','sum'),kept1=('factor',lambda z:(z>0).sum()),kept2=('gain2',lambda z:(z>0).sum()))
    wr(s,'rescue_counts')
def videos():
    x=rd('video')
    g=x.groupby(['channel','cohort','method'],as_index=False).sum(numeric_only=True)
    g['precision']=g.tp/g.pred
    g['recall']=g.tp/g.labels
    g['F1']=2*g.tp/(g.pred+g.labels)
    g['attn']=g.attn_sum/g.labels
    g['off_pct']=100*g.off_changed/g.off_samples
    g['off_rms']=(g.off_energy/g.off_samples)**.5
    del g['subject']
    wr(g,'video_results')
    a=rd('audit_video')
    summary=[];ri=[];roc=[];bs=[]
    for (ch,c),t in a.groupby(['channel','cohort']):
        base=g[(g.channel==ch)&(g.cohort==c)].set_index('method')
        assert base.loc['A0','tp']==t.matched.sum() and base.loc['A0','pred']==len(t)
        for name,col in [('A0',None),('Full','factor'),('V2','gain2'),('Guard','guard_gain')]:
            u=t if not col else t[t[col]>0]
            assert base.loc[name,'pred']==len(u) and base.loc[name,'tp']==u.matched.sum()
            for j in [0,1]:
                z=u[u.pass2==j]
                summary.append(dict(channel=ch,cohort=c,method=name,pass2=j,accepted=len(z),tp=z.matched.sum(),
                   extra=(1-z.matched).sum(),code2=(z.code==2).sum(),precision=z.matched.mean(),avg_gain=z[col].mean() if col else 1.))
        for phase in ['all','seed','rescue']:
            u=t if phase=='all' else t[t.pass2==int(phase=='rescue')]
            h=u.matched==1;n=h.sum();m=(~h).sum()
            auc=(rankdata(u.score)[h].sum()-n*(n+1)/2)/(n*m) if n*m else None
            roc.append(dict(channel=ch,cohort=c,phase=phase,n=len(u),tp=n,auc=auc))
            edges=[0,.43,.58,.70,.80,.90,1.001]
            for l,r in zip(edges,edges[1:]):
                z=u[(u.score>=l)&(u.score<r)]
                y=u[u.score>=l]
                ri.append(dict(channel=ch,cohort=c,phase=phase,lower=l,upper=r,n=len(z),tp=z.matched.sum(),precision=z.matched.mean(),
                   coverage=len(y)/len(u),risk=1-y.matched.mean(),tp_retained=y.matched.sum()/max(1,n)))
        # Paired resampling by ID in a cohort. Identical sessions/labels across channels.
        w=x[(x.channel==ch)&(x.cohort==c)]
        tab=w.groupby(['subject','method'])[['tp','pred','labels','off_energy','off_samples']].sum()
        n=w.subject.nunique()
        index=np.random.default_rng(1981).integers(n,size=(10000,n))
        def boot(name):
            j=tab.xs(name,level=1).to_numpy()[index].sum(axis=1)
            return np.array([2*j[:,0]/(j[:,1]+j[:,2]),np.sqrt(j[:,3]/j[:,4])])
        for name in ['Full','V2','Guard','NoP2']:
            d=boot(name)-boot('A0')
            for k,y in zip(['F1','off_rms'],d):
                lo,hi=np.quantile(y,[.025,.975])
                bs.append(dict(channel=ch,cohort=c,groups=n,method=name,metric=k,delta=base.loc[name,k]-base.loc['A0',k],lo=lo,hi=hi))
    for key,z in [('by_pass',summary),('reliability',ri),('rank_auc',roc),('video_ci',bs)]:wr(pd.DataFrame(z),key)
def check_erp():
    x=rd('erp')
    wr(x.groupby(['channel','method'],as_index=False)[['target','low_change','p3_abs','diff_err','pct']].mean(),'erp_results')
    a=rd('probe')
    a['flip']=(a.hit_up!=a.hit_down).astype(int)
    wr(a.groupby(['ratio','count','method'],as_index=False).agg(n=('gain','size'),mean_gain=('gain','mean'),median_gain=('gain','median'),err=('probe_err','mean'),paired=('paired_err','mean'),both_up=('hit_up','sum'),both_down=('hit_down','sum'),flip=('flip','sum')),'probe_results')
if __name__=='__main__':
    verify();synth();videos();check_erp()
    print('All input sizes, score tables, controller hashes and event counts verified.')
