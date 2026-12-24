import numpy as np
from protected_events import clean,variants,action
from cess_blr.strict_local import strict_local_clean
def test():
    r=np.random.default_rng(3)
    x=r.normal(size=6000)
    t=np.arange(len(x))
    for p,q in [(400,11),(1550,12),(3150,10),(5300,3)]:
        x=x+q*np.exp(-.5*((t-p)/13.)**2)
    for z in (x,-x,np.zeros(len(x)),r.normal(size=6000)):
        before=z.copy()
        a=variants(z,check=True)
        assert np.array_equal(a['A0'][0],strict_local_clean(z,200)[0])
        for k,(y,d) in a.items():
            assert np.array_equal(y,clean(z,200,method=k)[0])
            assert np.isfinite(y).all()
            mask=np.zeros(len(x),bool)
            for i,j in d['write_intervals']:mask[i:j]=True
            assert np.array_equal(y[~mask],z[~mask]) and np.array_equal(z,before)
        y,d=a['Guard']
        for e in d['audit']:
            sl=slice(e['start']+1,e['end']-1)
            g=e['guard_gain']
            assert 0<=g<=1 and (not e['pass2'] or g<=.5)
            assert np.allclose(y[sl]-z[sl],g*(a['A0'][0][sl]-z[sl]),atol=1e-12)
    assert len(clean(x)[1]['events'])>=3
    for z,fs in [(x,250),(x[:600],200),(np.array([np.nan]*6000),200),(x[:,None],200)]:
        try:clean(z,fs)
        except ValueError:pass
        else:raise AssertionError('Invalid input accepted')
    print('API, write support, gain limits and invalid-input tests passed')
if __name__=='__main__':test()
