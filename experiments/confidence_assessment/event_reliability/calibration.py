"""Diagnostic only. These estimates never enter any controller."""
from stats import *
def check():
    df=rd('audit_video')
    estimates=[]
    for (ch,c),d in df.groupby(['channel','cohort']):
        d=d.copy()
        d['bin']=np.digitize(d.score,[.43,.58,.70,.80,.90])
        for sid,test in d.groupby('subject'):
            train=d[d.subject!=sid]
            out=test.copy()
            for name,keys in [('prior',[]),('stage',['pass2']),('score_bin',['bin']),('stage_bin',['pass2','bin'])]:
                if not keys:out[name]=(train.matched.sum()+.5)/(len(train)+1.)
                else:
                    tab=train.groupby(keys).matched.agg(['sum','size'])
                    tab[name]=(tab['sum']+.5)/(tab['size']+1.)
                    out=out.merge(tab[[name]],left_on=keys,right_index=True,how='left')
                    out[name]=out[name].fillna(.5)
            estimates.append(out[['session','subject','channel','cohort','at','pass2','score','matched','prior','stage','score_bin','stage_bin']])
    r=pd.concat(estimates,ignore_index=True)
    assert len(r)==len(df) and not r.isna().any().any()
    wr(r,'calibration_oof')
    results=[]
    def evaluate(u):
        for k in ['prior','stage','score','score_bin','stage_bin']:
            z=u[k].to_numpy();y=u.matched.to_numpy()
            err=0.
            for i in range(10):
                mask=np.minimum(9,np.floor(10*z).astype(int))==i
                err+=abs(sum(z[mask]-y[mask]))/len(z)
            results.append(dict(channel=ch,cohort=c,phase=phase,predictor=k,n=len(y),
                observed=y.mean(),mean_pred=z.mean(),brier=np.mean((z-y)**2),ece10=err))
    for (ch,c),d in r.groupby(['channel','cohort']):
        for phase in ['all','seed','rescue']:
            evaluate(d if phase=='all' else d[d.pass2==int(phase=='rescue')])
    wr(pd.DataFrame(results),'calibration')
    print('Cross-fit diagnostics',len(r),'rows')
if __name__=='__main__':check()
