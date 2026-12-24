"""Blind morphology, local scale and leave-one-out agreement, fixed 200 Hz."""
import numpy as np
from cess_blr.detect import lowpass
T=np.arange(-60,61)
def unit(a):
    z=a-a.mean(axis=-1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-18)
BANK=unit(np.array([np.exp(-.5*(T/np.where(T<0,w,w*r))**2)
                    for w in [6.,9.,12.,16.,21.] for r in [.75,1.,1.4,1.8]]))
def shape_r2(z):
    below=np.where(z<=.12*z[0])[0]
    n=max(5,int(below[0])+1 if len(below) else len(z))
    a=z[:n];u=np.arange(len(a))
    return max(0.,float(-unit(a)@unit(u)))**2
def half(z):
    i=np.flatnonzero(z<z[0]*.5)
    return int(i[0]) if len(i) else len(z)
def measure(x,diag):
    events=diag['events']
    if not events:return []
    z=lowpass(x,200,12.)
    z-=np.median(z)
    eps=max(1.e-14,1.e-10*np.max(abs(z)))
    sigma=max(eps,diag.get('sigma_bg_lf',np.median(abs(z))/.67449))
    keep=np.ones(len(z),bool)
    for e in events:keep[max(0,e['peak']-60):e['peak']+61]=False
    F=[];waves=[]
    for e in events:
        p=e['peak'];edges=int(p<60 or p+60>=len(z))
        q=np.clip(T+p,0,len(x)-1)
        s=1. if z[p]>=0 else -1.
        u=z[q]*s
        l=np.median(u[:16]);r=np.median(u[-16:])
        w=u-np.linspace(l,r,121)
        win=slice(max(0,p-400),p+401)
        bg=z[win][keep[win]]
        mad=np.median(abs(bg-np.median(bg)))/.67448975 if len(bg)>100 else sigma
        sd=np.clip(mad,.70*sigma,3*sigma)
        mag=max(w[60],eps)
        a=w[60::-1];b=w[60:]
        lw=half(a);rw=half(b)
        h=np.std(x[q]-s*u)
        wav=unit(w);waves.append(wav)
        corr=float(max(BANK@wav))
        f=dict(peak=int(p),start=int(e['start']),end=int(e['end']),pass2=int(e['source']=='pass2'),
             z=float(e['peak_z']),env=float(e['envelope_z']),swt=float(e['similarity']),edge=edges,
             sign=int(s),loc=mag/sd,bar=mag/sigma,slope=abs(l-r)/mag,noise=sd/sigma,
             neg=max(0.,-w.min()/mag),gauss=corr,rise=shape_r2(a),fall=shape_r2(b),
             width=5*(lw+rw-1),duration=5*(e['end']-e['start']),hf=h/mag)
        F.append(f)
    for i,f in enumerate(F):
        others=[j for j,g in enumerate(F) if j!=i and not g['pass2'] and g['sign']==f['sign'] and not g['edge']]
        f['refs']=len(others)
        f['loo']=float(waves[i]@unit(np.median([waves[j] for j in others],0))) if others else 0.
        f['votes']=sum(int(waves[j]@waves[i]>=.80) for j in others)
    return F
