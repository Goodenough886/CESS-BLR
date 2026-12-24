"""Frozen branch and support checks for the two research-only core alternatives."""
import unittest
import numpy as np
from cess_blr import protected_clean
from cess_blr.core_selective import selective_clean, _weight
from cess_blr.core_peer import peer_clean, _rank_template
from cess_blr.protected import PROFILE
from test_standalone_protected import example


class CoreComparison(unittest.TestCase):
    def test_ranked_central_shape(self):
        rows=np.stack([np.sin(np.linspace(0,2*np.pi,281))*i for i in (1,2,3,4,5)])
        ref=_rank_template(rows,200)
        rows[-1]*=100
        np.testing.assert_allclose(_rank_template(rows,200),ref,atol=1.e-8)

    def test_energy_objective(self):
        v=np.ones(40)
        self.assertEqual(_weight(v,v,1.),0.)
        self.assertAlmostEqual(_weight(2*v,-v,1.),1.,places=2)
        self.assertEqual(_weight(v,np.zeros_like(v),3.),0.)

    def test_unchanged_when_profile_is_unknown(self):
        for fn in (peer_clean,selective_clean):
            for x in (example()[0],np.ones(500),example()[0][:400]):
                self.assertEqual(fn(x)[0].tobytes(),protected_clean(x)[0].tobytes())
            with self.assertRaises(ValueError):
                fn(np.ones(320),filter_profile="unknown_profile")

    def test_core_support(self):
        for fs in (200,256):
            x=example(fs)[0]
            for fn in (peer_clean,selective_clean):
                raw=x.copy()
                y,d=fn(x,fs,filter_profile=PROFILE)
                base,prior=protected_clean(x,fs,filter_profile=PROFILE)
                self.assertEqual(prior["write_intervals"],d["write_intervals"])
                self.assertEqual(prior["protected_events"],d["protected_events"])
                allowed=np.zeros(len(y),bool)
                for a,b in prior["base_write_intervals"]:
                    allowed[a:b]=True
                self.assertEqual(base[~allowed].tobytes(),y[~allowed].tobytes())
                self.assertEqual(raw.tobytes(),x.tobytes())
                self.assertTrue(np.isfinite(y).all())
                self.assertTrue((base!=y).any())
                other=fn(-2*x,fs,filter_profile=PROFILE)[0]
                np.testing.assert_allclose(other,-2*y,atol=1.e-7)
                for e in d.get("peer_adjustments",[]):
                    self.assertGreaterEqual(e["peers"],4)
                    self.assertGreaterEqual(e["similarity"],.85)


if __name__=="__main__":
    unittest.main()
