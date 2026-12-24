"""External Fp1 study. Transform and split using quality exclusions only."""
from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import csv,json,hashlib,re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.io import savemat,loadmat
from scipy.ndimage import median_filter
from scipy.signal import butter,sosfiltfilt,resample_poly
from cess_blr.protected import protected_clean,PROFILE
from cess_blr.refine import intervals
FS=200
N=6000
GUARD=120
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_raw(p,channel=1):
    session=p.name.split('_')[0]
    group=p.parent.name[-2:]
    sub=int(re.search(r'\d+',session)[0])
    f=p.with_name(session+'_labels.csv')
    io=group=='IO'
    data=np.loadtxt(p,delimiter=';' if io else ',',skiprows=1 if io else 5,usecols=(0,1,2))
    assert np.isfinite(data).all()
    orig=len(data)
    if not io:data=data[:50001]
    t=data[:,0]
    if io:
        assert np.max(np.abs(t-np.arange(len(t))/250))<.002
    k=int(np.floor((len(t)-1)*200/250+1.e-8))+1 if io else 40000
    with f.open(encoding='utf-8-sig') as fh:lab=list(csv.reader(fh))
    assert lab[0][0]=='corrupt'
    nc=int(lab[0][1])
    assert lab[nc+1][0]=='blinks'
    valid=np.ones(k,bool)
    bad=[]
    for row in lab[1:nc+1]:
        a,b=map(float,row[:2])
        l=max(0,int(np.floor(a*200+1.e-8)))
        r=min(k,int(np.ceil(b*200-1.e-8))) if b!=-1 else k
        valid[l:r]=False
        bad.append([l,r])
    desc=dict(session=session,group=group,subject=sub,raw_rows=orig,used_rows=len(t),samples=k,
              counter_jumps=0 if io else int(np.sum((np.diff(t)%256)!=1)),
              bad_samples=int((~valid).sum()),intervals=bad,hash_data=sha(p),hash_labels=sha(f))
    labels=[]
    for j,row in enumerate(lab[nc+2:]):
        sec=float(row[0]);code=int(row[1])
        assert code in (0,1,2)
        pk=round(sec*FS)
        reason='outside' if not 0<=pk<k else ('corrupt' if not valid[pk] else 'valid')
        labels.append(dict(session=session,group=group,subject=sub,label=j,sec=sec,peak=pk,code=code,reason=reason))
    assert len(set(z['peak'] for z in labels))==len(labels)
    return desc,labels,valid,data[:,channel].copy()

def preprocess(v,length):
    # Handle resampler endpoints after removing DC. The waveform is in microvolts.
    y=resample_poly(v-v.mean(),4,5)
    assert len(y)>=length
    return sosfiltfilt(butter(4,[.5,40],fs=FS,btype='bandpass',output='sos'),y)[:length]
def tile(a,b):
    # Spread any overlap evenly. Only the central ownership interval is scored.
    n=int(np.ceil((b-a)/N))
    assert b-a>=N
    starts=np.rint(np.linspace(a,b-N,n)).astype(int)
    seams=(starts[:-1]+starts[1:]+N)//2
    assert max(np.diff(starts),default=N)<=N
    return [(int(s),int(c),int(e)) for s,c,e in zip(starts,np.r_[a,seams],np.r_[seams,b])]
def arrange(p,channel=1):
    m,y,valid,data=load_raw(p,channel)
    k=m['samples']
    rows=[]
    short=0
    for mode in ('clean','whole'):
        parts=intervals(valid) if mode=='clean' else [(0,k)]
        for a,b in parts:
            if b-a<N:
                short+=b-a
                continue
            # Quality boundaries are specified in seconds on both acquisition grids.
            i=int(np.ceil(a*1.25-1.e-9));j=int(np.ceil(b*1.25-1.e-9))
            if b==k:j=len(data)
            u=preprocess(data[i:j],b-a)
            margin=GUARD if mode=='clean' else 0
            for s,lo,hi in tile(a,b):
                z=u[s-a:s-a+N].copy()
                tag=dict(session=m['session'],group=m['group'],subject=m['subject'],mode=mode,
                      start=s,lo=max(lo,a+margin),hi=min(hi,b-margin),frag_start=a,frag_end=b)
                tag['x_sha']=hashlib.sha256(z.tobytes()).hexdigest()
                rows.append((tag,z))
    m['short_samples']=short
    return m,y,rows
