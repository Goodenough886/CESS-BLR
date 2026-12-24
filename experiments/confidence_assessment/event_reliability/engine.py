"""Frozen baseline utilities for the matched comparison."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[env]='1'
from dataclasses import replace
import numpy as np
from cess_blr.core import process_epoch,_predictor
from cess_blr.detect import detect,location_scale,lowpass
from cess_blr.subspace import references,aligned,regressors,_basis
from cess_blr.estimate import project,estimate
from cess_blr.optimized import optimized_config
from cess_blr.strict_local import apply_profile,strict_local_profile,strict_local_clean,unbounded_slow_ablation_profile
from cess_blr.refine import intervals
FS=200
C=optimized_config(FS)
P=strict_local_profile()
E=unbounded_slow_ablation_profile()
def support(n,d):
    ok=np.zeros(n,bool)
    for a,b in d['write_intervals']:ok[a:b]=True
    return ok
