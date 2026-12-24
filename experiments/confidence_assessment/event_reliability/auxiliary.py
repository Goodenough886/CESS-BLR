from design import *
from signals import preprocess
from scipy.optimize import linear_sum_assignment
def load_erp(i):
    def p(k):return EXT_CACHE/'ERP'/f'sub-{i:03d}_task-P3_{k}'
    def tsv(k):
        with p(k).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='\t'))
    names=[v['name'] for v in tsv('channels.tsv')]
    a=np.memmap(p('eeg.fdt'),dtype='<f4',mode='r').reshape(-1,len(names))
    def sig(k):return a[:,names.index(k)].astype(float)
    ref=.5*(sig('P9')+sig('P10'))
    channels={k:preprocess(sig(k)-ref,1024) for k in ['Fz','Pz','FP1']}
    e=preprocess(sig('FP2')-sig('VEOG_lower'),1024)
    onset=[];target=[]
    for ev in tsv('events.tsv'):
        if ev['trial_type']!='stimulus':continue
        try:code=int(ev['value'])
        except ValueError:continue
        if not (1<=code%10<=5 and 1<=code//10<=5):continue
        t=round(FS*float(ev['onset']))
        if t>=40 and t+160<len(e):
            onset.append(t);target.append(code//10==code%10)
    return channels,e,np.asarray(onset),np.asarray(target)
def epochs(x,ix):
    z=x[ix]
    return signal.sosfiltfilt(signal.butter(4,15.,fs=200,output='sos'),z-z[:,:41].mean(axis=1,keepdims=True),axis=-1)
def p3_piece(i):
    x,v,on,t=load_erp(i)
    ix=on[:,None]+np.arange(-40,161)
    e=epochs(x['Pz'],ix)
    ok=np.ptp(v[ix],axis=1)<100
    if min(sum(ok&t),sum(ok&~t))<5:return None
    return (e[ok&t].mean(0)-e[ok&~t].mean(0))[70:191]*signal.windows.tukey(121,.4)
def match(t,p,j):
    if not len(p) or not len(t):return {}
    c=abs(np.subtract.outer(t,p))
    a,b=linear_sum_assignment(np.where(c<=j,c,(len(p)+len(t)+1)*(j+1)))
    return {int(i):int(q) for i,q in zip(a,b) if c[i,q]<=j}
