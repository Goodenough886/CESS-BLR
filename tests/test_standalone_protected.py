"""Deterministic tests of the optional post-processor, no data archive required."""
import unittest
from functools import partial
import numpy as np
from scipy.signal import butter, sosfiltfilt

from cess_blr import adaptive_clean, protected_clean, overlap_add_clean
from cess_blr.protected import PROFILE, _extend_protected, _regress


def example(fs=200, filtered=True, slow=False):
    t = np.arange(30*fs)/fs
    blink = np.zeros_like(t)
    wave = np.zeros_like(t)
    events = []
    for p, a in zip(range(2, 29, 3), [90,180,75,130,145,70,165,100,200]):
        u = t-p
        z = u/np.where(u<0,.105,.19)
        blink += .5*a*(1+np.cos(np.pi*np.clip(z,-1,1)))
        wave -= .15*a*np.exp(-.5*((u-.39)/.096)**2)
        events.append(dict(peak=p*fs,start=p*fs-round(.14*fs),end=p*fs+round(.22*fs)))
    sos = butter(4,[.5,40.],fs=fs,btype="bandpass",output="sos")
    rng = np.random.default_rng(3001)
    x = (sosfiltfilt(sos,blink) if filtered else blink)+rng.standard_normal(len(t))*2.5
    x += 4*np.sin(2*np.pi*8.4*t)
    if slow:
        x += wave
    d = dict(adaptive=True,events=events,skipped=[],
             write_intervals=[(q["start"]+1,q["end"]-1) for q in events])
    return x,d


class ProtectedTest(unittest.TestCase):
    def test_conditional_independence(self):
        x,d = example()
        y,k = _extend_protected(x,x,d,200.,PROFILE)
        e = next(v for v in k["protected_events"] if v["side"]==1)
        a,b=e["start"],e["end"]
        # Holding the detector output fixed isolates the second stage. More
        # evidence on the held-out side must not increase the fitted correction.
        zz = x.copy()
        zz[a:b] += x[a:b]-y[a:b]
        out,info = _extend_protected(zz,zz,d,200.,PROFILE)
        same = next(v for v in info["protected_events"] if v["peak"]==e["peak"] and v["side"]==1)
        self.assertGreater(same["score"],e["score"])
        np.testing.assert_allclose((zz-out)[a:b],(x-y)[a:b],rtol=0,atol=1.e-12)
        self.assertEqual(same["gain"],e["gain"])
        # Observed evidence can veto the frozen prediction.
        zz[a:b] = 100.
        out,info = _extend_protected(zz,zz,d,200.,PROFILE)
        np.testing.assert_array_equal(out[a:b],zz[a:b])

    def test_intercept_and_area(self):
        a = np.array([10.,20.,30.,40.,50.])
        h = np.outer(a,[.4,.6,.55])
        intercept = np.array([2.,3.,4.])
        beta, common, gain = _regress(h,.7*h+intercept,np.arange(5))
        self.assertAlmostEqual(beta,.7)
        self.assertAlmostEqual(gain,1.)
        np.testing.assert_allclose(common,intercept)
        self.assertIsNone(_regress(h,np.tile(intercept,(5,1)),np.arange(5)))
        self.assertIsNone(_regress(np.ones_like(h),h,np.arange(5)))

    def test_no_filter_few_data_or_bad_profile(self):
        x,_=example()
        for z in (x[:500],x[:1300],x,np.ones(601),x.astype(np.float32)):
            y,d = protected_clean(z)
            self.assertEqual(y.tobytes(),adaptive_clean(z)[0].tobytes())
            self.assertFalse(d["protected_events"])
        for z in (x[:500],x[:1300],np.ones(601)):
            self.assertEqual(protected_clean(z,filter_profile=PROFILE)[0].tobytes(),
                             adaptive_clean(z)[0].tobytes())
        with self.assertRaises(ValueError):
            protected_clean(x,filter_profile="arbitrary")
        for z in (np.full(200,np.nan),np.zeros((1,200)),x[:10]):
            with self.assertRaises(ValueError):
                protected_clean(z,filter_profile=PROFILE)

    def test_bilateral_control(self):
        x,d=example(filtered=False,slow=True)
        out,info=_extend_protected(x,x,d,200.,PROFILE)
        self.assertFalse(info["protected_events"])
        self.assertGreater(info["protected_reasons"].get("asymmetric_peers",0),0)
        np.testing.assert_array_equal(out,x)

    def test_groups(self):
        x,d=example()
        # Bridge all detected peaks with skipped detections. No independent group.
        d["skipped"]=[dict(peak=p*200,start=p*200-20,end=p*200+21)
                      for p in range(2,29) if (p-2)%3]
        y,info=_extend_protected(x,x,d,200.,PROFILE)
        self.assertEqual(info["protected_status"],"insufficient_groups_or_context")
        np.testing.assert_array_equal(x,y)

    def test_support_and_equivariance(self):
        for fs in (200,256):
            x,_=example(fs)
            fn=partial(protected_clean,filter_profile=PROFILE)
            y,info=fn(x,fs)
            base,d=adaptive_clean(x,fs)
            self.assertTrue(info["protected_events"])
            self.assertEqual(d["write_intervals"],info["base_write_intervals"])
            extra=np.zeros(len(x),bool)
            for q in info["protected_events"]:
                a,b,p=q["start"],q["end"],q["peak"]
                self.assertGreater(q["score"],0)
                self.assertGreater(q["cv_gain"],.05)
                self.assertGreaterEqual(q["peers"],4)
                self.assertLessEqual(max(abs(p-a),abs(p-b+1)),round(.6*fs))
                self.assertFalse(extra[a:b].any())
                extra[a+1:b-1]=True
            self.assertTrue(np.any(y!=base))
            self.assertEqual(base[~extra].tobytes(),y[~extra].tobytes())
            for a,b in d["write_intervals"]:
                self.assertFalse(extra[a:b].any())
            np.testing.assert_allclose(fn(-2*x,fs)[0],-2*y,atol=1e-8)
            self.assertTrue(np.isfinite(overlap_add_clean(np.tile(x,2),fs,fn=fn)).all())


if __name__=="__main__":
    unittest.main()
