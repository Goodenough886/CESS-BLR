"""Paired exploratory F1 contrast against complete upstream removal of the second pass."""
from stats import *
def compare():
    v=rd('video');rows=[]
    for (ch,c),t in v.groupby(['channel','cohort']):
        a=t.groupby(['subject','method'])[['tp','pred','labels']].sum()
        n=t.subject.nunique()
        b=np.random.default_rng(1981).integers(n,size=(10000,n))
        def f1(k):
            t=a.xs(k,level=1).to_numpy()
            full=t.sum(axis=0)
            z=t[b].sum(axis=1)
            return 2*full[0]/(full[1]+full[2]),2*z[:,0]/(z[:,1]+z[:,2])
        value,rep=f1('Guard');ref,base=f1('NoP2')
        lo,hi=np.quantile(rep-base,[.025,.975])
        rows.append(dict(channel=ch,cohort=c,delta=value-ref,lo=lo,hi=hi))
    return pd.DataFrame(rows)
if __name__=='__main__':print(compare().to_string(index=False))
