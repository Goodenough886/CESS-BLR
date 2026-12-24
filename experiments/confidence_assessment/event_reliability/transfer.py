"""Extra backgrounds and new peak timings for V2. The same donor identities are reused."""
from auxiliary import *
from protected_events import GROUPS,variants
from develop import write
from concurrent.futures import ProcessPoolExecutor
@lru_cache(1)
def unused():
    mat=loadmat(BANK,variable_names=['S','ID'])
    ref={int(i):s for (i,level),s in zip(mat['ID'],mat['S']) if level==-7}
    ids=np.random.default_rng(20261219).permutation(100)[65:]
    assert not (set(ids)&{k for k,_ in bank()})
    return [(int(j),band(resample_poly(ref[j]-ref[j].mean(),200,256))) for j in ids]
def one(ix):
    v=PAIRS[ix];i=v['donor']
    rng=np.random.default_rng(547301+ix)
    peaks=[int(rng.integers(l,h)) for l,h in [(2150,3850),(450,1550),(4450,5500)]]
    eye=donor(i)
    pieces=rng.choice([j for j in range(len(eye)) if j!=v['piece']],3,replace=False)
    waves=[]
    for p,j in zip(peaks,pieces):
        wave=np.zeros(N);wave[p-44:p+65]=v['sign']*eye[j][1]
        wave=band(wave)
        waves.append(wave/abs(wave[p]))
    bg=[('R01',v['bg'],mm(v['bg'],1))]
    if ix<35:bg.append(('Reserve',*unused()[ix]))
    result=[]
    for src,bgid,s in bg:
        sig=robust(s)
        for n,r in [(0,0)]+[(n,r) for n in (1,3) for r in (3,6,12)]:
            x=s+sig*(r*waves[0]+(8*waves[1]+9*waves[2] if n==3 else 0.))
            ps=peaks[:n];p=peaks[0];center=slice(p-20,p+21)
            off=np.ones(N,bool)
            for q in ps:off[q-120:q+121]=False
            m=variants(x)
            for k in ['Raw']+GROUPS:
                if k=='Raw':z=x;pred=[]
                else:
                    z,d=m[k];pred=[e['peak'] for e in d['events']]
                h=match(np.array(ps),np.array(pred),20)
                err=z-s
                result.append(dict(src=src,bg=bgid,donor=i,case=ix,ratio=r,count=n,method=k,
                   p=p,piece=pieces[0],signature=sha(x),sigma=sig,accepted=len(pred),extra=len(pred)-len(h),
                   hit=int(0 in h) if n and k!='Raw' else None,changed=int(not np.array_equal(z,x)),
                   rrmse=rms(err)/rms(s),low_sd=rms(band(err,.5,8)[center])/sig if n else None,
                   off_sd=rms((z-x)[off])/sig,output_sha=sha(z)))
    return result
def run():
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as pool:
        r=[a for ra in pool.map(one,range(65)) for a in ra]
    assert len(r)==700*(1+len(GROUPS))
    write('transfer',r)
if __name__=='__main__':run()
