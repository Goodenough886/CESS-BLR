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
