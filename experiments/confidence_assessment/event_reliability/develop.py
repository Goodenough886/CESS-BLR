"""Design partition only. Does not open any test signals."""
from auxiliary import *
from features import measure
from concurrent.futures import ProcessPoolExecutor
def write(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(name,len(rows),flush=True)
def train(v):
    s=mm(v['bg'],2)
    sig=robust(s)
    i=v['donor']
    eye=donor(i)
    pos=[3000,1300,4200,2100,5100]
    amps=[1,8,9,7,8]
    ar=[]
    for j,p in enumerate(pos):
        u=np.zeros(N)
        u[p-44:p+65]=v['sign']*eye[j%len(eye)][1]
        a=band(u)
        ar.append(a*(sig*amps[j]/abs(a[p])))
    rows=[]
    for n,r in [(0,0)]+[(n,r) for n in (1,5) for r in (3,6,12)]:
        x=s+r*ar[0]+sum(ar[1:n])
        y,d=strict_local_clean(x,FS)
        ff=measure(x,d)
        h=match(np.array(pos[:n]),np.array([t['peak'] for t in ff]),20)
        for j,f in enumerate(ff):
            k=next((k for k,q in h.items() if q==j),-1)
            sl=slice(f['start']+1,f['end']-1)
            c=x[sl]-y[sl]
            oracle=c@(x[sl]-s[sl])/max(c@c,1.e-14)
            rows.append(dict(bg=v['bg'],donor=i,count=n,ratio=r,inj=int(k>=0),target=int(k==0),oracle=oracle,**f))
    return rows
def run():
    calibrate=json.loads((HERE/'development.json').read_text())
    for k,n in [('donor',16),('bg',44)]:
        ids={a[k] for a in calibrate}
        assert len(ids)==n and not (ids&{a[k] for a in PAIRS})
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as ex:
        write('development',[r for chunk in ex.map(train,calibrate) for r in chunk])
if __name__=='__main__':run()
