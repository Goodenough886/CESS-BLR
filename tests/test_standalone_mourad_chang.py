"""Core modifications and detector adapter. Does not require MATLAB."""
import unittest
import numpy as np
from cess_blr.core_gssd import gssd, knee, group_power
from cess_blr.core_apex import apex_clean, FIR6
from cess_blr.core_sdw import proposals, restricted_comparison, fit_gain, Proposal
from cess_blr.protected import PROFILE, protected_clean
from test_standalone_protected import example


class EBTest(unittest.TestCase):
    def test_intervals_and_sentinel(self):
        x = np.zeros(6000)
        x[5000] = -100
        a = np.array([[1593,1613]],dtype=np.uint16)
        ranges = [a,a]
        self.assertEqual(proposals(x,200,ranges,[-1,220]),[])
        e, = proposals(x,200,ranges,[-1,220],dual=True)
        self.assertEqual((e.start,e.stop,e.peak,e.sign),(4975,5039,5000,-1))
        self.assertEqual(proposals(x,200,ranges,[np.nan,0],dual=True),[])

    def test_gain_reject_central_perturbation(self):
        t = np.arange(-42,51)
        h = np.exp(-.5*(t/16.)**2)
        z = 4+2*h
        z[np.abs(t)<=10] += 10.
        self.assertAlmostEqual(fit_gain(h,z,42,200,True),2)
        self.assertIsNone(fit_gain(h,-z,42,200,True))

    def test_two_disjoint_regions(self):
        x = np.zeros(260)
        x[50] = 100.
        y = x.copy()
        y[35:66] -= 12
        mask = x!=y
        events = [Proposal(42,65,50,1),Proposal(145,180,160,1),
                  Proposal(147,181,160,1),Proposal(203,230,210,-1)]
        alt,accepted = restricted_comparison(x,y,mask,events,np.ones(260),np.ones(260)*8)
        self.assertEqual(accepted,[160])
        self.assertTrue(np.all(alt["Extra6"][mask]==y[mask]))
        self.assertTrue(np.all(alt["Apex6"][~mask]==y[~mask]))
        np.testing.assert_array_equal(alt["Combined6"],np.where(mask,alt["Core6"],alt["Extra6"]))
        fallback,_ = restricted_comparison(x,y,mask,events,np.ones(260),np.zeros(260))
        for a in fallback.values():
            np.testing.assert_array_equal(a,y)

    def test_group_power_and_knee(self):
        z = np.array([1.,3.,-2.,2.,1.])
        q = z**2-.9*np.r_[0.,z[:-1]]*np.r_[z[1:],0.]
        expected = [q[max(0,i-1):i+2].mean() for i in range(5)]
        np.testing.assert_allclose(group_power(z,1),expected)
        self.assertEqual(knee(np.array([1.,2.,10.,0.])),2.)

    def test_gssd_pass_and_bound(self):
        x = np.random.default_rng(123).normal(0,20,2000)
        x[700:780] += 200
        first = gssd(x,outer=1)
        residual = gssd(x,residual_update=True)
        np.testing.assert_allclose(first.artifact,residual.first)
        np.testing.assert_allclose(first.artifact,first.weight*x.round(6))
        self.assertTrue(np.all(np.abs(residual.artifact)<=np.abs(x.round(6))+1.e-9))
        self.assertTrue(np.all(residual.artifact*x>=0))
        np.testing.assert_array_equal(gssd(np.zeros(180)).artifact,0)
        with self.assertRaises(ValueError):
            gssd(np.full(100,np.nan))

    def test_apex_support(self):
        self.assertEqual(len(FIR6),100)
        np.testing.assert_array_equal(FIR6,FIR6[::-1])
        x=example()[0]
        old,d=protected_clean(x,200,filter_profile=PROFILE)
        y,info=apex_clean(x,200,filter_profile=PROFILE)
        self.assertTrue(np.any(old!=y))
        inside=np.zeros(len(x),bool)
        for a,b in d["base_write_intervals"]:
            inside[a:b]=True
        near=np.zeros(len(x),bool)
        for p in info["apex_centres"]:
            near[max(0,p-20):p+21]=True
        self.assertTrue(np.all(y[~(near&inside)]==old[~(near&inside)]))
        np.testing.assert_allclose(apex_clean(-x,200,filter_profile=PROFILE)[0],-y,atol=1.e-7)

    def test_profile_fallback(self):
        for fs,profile in [(200,"unknown"),(256,PROFILE)]:
            x=example(fs)[0]
            for z in (x,x[:440],np.ones(1800)):
                a=apex_clean(z,fs,filter_profile=profile)[0]
                b=protected_clean(z,fs,filter_profile=profile)[0]
                self.assertEqual(a.tobytes(),b.tobytes())


if __name__ == "__main__":
    unittest.main()
