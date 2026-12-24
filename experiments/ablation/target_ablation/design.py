"""Fixed input design. EOG peaks set the challenge only and are never used by the estimator."""
from engine import *
from signals import mm,band,snippets,detect_eog,EXT_CACHE,N,signal,resample_poly
from functools import lru_cache
from pathlib import Path
import json,csv,hashlib,os
from scipy.io import loadmat
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('ABL_OUT',HERE/'out'))
PAIRS=json.loads((HERE/'pairs.json').read_text())
assert len(PAIRS)==65 and len({v['donor'] for v in PAIRS})==24 and len({v['bg'] for v in PAIRS})==65
BANK=Path(os.environ.get('JSEN_1A',EXT_CACHE.parents[1]/'1A.mat'))
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def rms(x):return np.sqrt(np.mean(x*x))
def robust(x):
    u=signal.sosfiltfilt(signal.butter(4,12.,fs=200,output='sos'),x)
    return np.median(abs(u-np.median(u)))/.6744897501960817
@lru_cache(1)
def bank():
    mat=loadmat(BANK,variable_names=['S','ID'])
    ref={int(i):s for (i,level),s in zip(mat['ID'],mat['S']) if level==-7}
    ids=np.random.default_rng(20261219).permutation(100)[:65]
    return [(int(j),band(resample_poly(ref[j]-ref[j].mean(),200,256))) for j in ids]
@lru_cache(32)
def donor(i):
    def path(k):return EXT_CACHE/'ERP'/f'sub-{i:03d}_task-P3_{k}'
    def rows(k):return list(csv.DictReader(path(k).open(encoding='utf-8-sig'),delimiter='\t'))
    names=[r['name'] for r in rows('channels.tsv')]
    start=round(FS*float(next(r['onset'] for r in rows('events.tsv') if r['trial_type']=='stimulus')))+6*N
    a=np.memmap(path('eeg.fdt'),dtype='<f4',mode='r').reshape(-1,len(names))
    e=a[:,names.index('FP2')].astype(float)-a[:,names.index('VEOG_lower')].astype(float)
    u=resample_poly(e-e.mean(),FS,1024)
    wave,q,_=detect_eog(band(u)[start:])
    ps=[int(p) for p in q if p>=80 and p+80<wave.size and abs(wave[p])<=500]
    pieces=[]
    for p in ps:
        v=u[start+p-44:start+p+65].copy()
        v-=np.linspace(v[0],v[-1],len(v))
        v*=signal.windows.tukey(len(v),.35)
        if abs(v[44])>=.5*abs(v).max() and abs(v[44])>=25.:
            pieces.append((p+start,v/v[44]))
    return pieces
@lru_cache(5000)
def pulse(i,j):
    buf=np.zeros(6000)
    buf[2956:3065]=donor(i)[j][1]
    z=band(buf)
    # Restrict additional blinks to +/-0.9 s. Keep the central event bitwise identical at all counts.
    return z[2820:3181]/abs(z[3000])*signal.windows.tukey(361,.22)
@lru_cache(64)
def mainpieces(i):return snippets(i)
def setup(ix):
    v=PAIRS[ix];i=v['donor'];j=v['piece'];sgn=v['sign']
    s=mm(v['bg'],2);sig=robust(s)
    idx,t=bank()[ix]
    bg={'R02':s,'Screened':t*(sig/robust(t))}
    eye=donor(i);assert np.array_equal(mainpieces(i)[j],eye[j][1])
    p=3000
    a=np.zeros(N);a[p-44:p+65]=sgn*eye[j][1];a=band(a)
    a*=sig/abs(a[p])
    assert len(eye)>=12,(i,len(eye))
    rng=np.random.default_rng(20261219+int(v['bg']))
    slots=np.array([u for b in [450,900,1350,1800,2250,2700] for u in rng.permutation([-b,b])])
    slots=slots[:11]+rng.integers(-18,19,size=11)+3000
    assert min(np.diff(np.sort(np.r_[slots,3000])))>378
    peaks=[int(u) for u in slots]
    amps=rng.uniform(7,10,11)
    shape=pulse(i,j)[135:226]
    scores=[(float(np.corrcoef(shape,pulse(i,k)[135:226])[0,1]),k) for k in range(len(eye)) if k!=j]
    scores.sort()
    # The same assignment of ranks to timing slots is used at both similarity levels.
    rank=rng.permutation(11)
    trains={};details=[]
    for arm,pool in [('Near',scores[-11:]),('Far',scores[:11])]:
        pieces=[];rho=[]
        for m,r in enumerate(rank):
            sim,k=pool[r];t0=peaks[m]
            u=np.zeros(N);u[t0-180:t0+181]=sgn*sig*amps[m]*pulse(i,k)
            pieces.append(u);rho.append(sim)
            details.append(dict(bg=v['bg'],donor=i,bank=int(idx),shape=arm,order=m+1,t=t0,ratio=amps[m],similarity=sim,
                 center_pos=eye[j][0],support_pos=eye[k][0],distinct_eye=len(eye),sign=sgn))
        trains[arm]=(np.cumsum(pieces,axis=0),np.array(rho))
    return v,bg,sig,a,trains,peaks,details

def design(ix):
    v,bg,sig,a,trains,peaks,details=setup(ix)
    for src,s in bg.items():
        for ratio,count in [(0,0),(3,1),(6,1),(12,1)]+[(6,n) for n in (2,3,5,8,12)]+[(3,5),(12,5)]:
            z=s+ratio*a
            for arm in (['Solo'] if count<=1 else ['Near','Far']):
                if count<=1:x=z.copy();sim=None
                else:
                    train,corr=trains[arm];x=z+train[count-2];sim=float(corr[:count-1].mean())
                assert np.array_equal(z[2880:3121],x[2880:3121])
                ps=([3000]+peaks[:count-1]) if count else []
                tag=dict(bg=v['bg'],donor=v['donor'],src=src,ratio=ratio,count=count,shape=arm,ncc=sim,sigma=sig,signature=sha(x))
                yield tag,s,x,ps
