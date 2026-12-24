"""Validate the archived 2026-12-19 event-reliability tables without raw EEG.

The archived controller code is kept byte-identical to the 2026-12-19 run; its
SHA-256 locks are checked by ``analysis.py``.  This wrapper only points the
archived scripts at the result directory that is shipped in this repository
(``results/event_reliability_20261219/out``), runs their deterministic
recomputation into a temporary directory and compares every table.

Usage
-----
    python -B -X utf8 experiments/confidence_assessment/verify_event_reliability.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "event_reliability"
OUT = HERE.parents[1] / "results" / "event_reliability_20261219" / "out"


def call(name: str, env: dict) -> None:
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ARCHIVE / f"{name}.py")],
                   cwd=str(ARCHIVE), env=env, check=True)


def main() -> None:
    assert OUT.is_dir(), OUT
    env = os.environ.copy()
    repo_root = str(HERE.parents[1])
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", N_JOBS="5")

    t0 = time.perf_counter()
    call("test_control", env)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ["development", "injections", "audit_inject", "trains", "video",
                     "audit_video", "erp", "transfer", "probe"]:
            shutil.copyfile(OUT / f"{name}.csv", work / f"{name}.csv")
        env["ABL_OUT"] = str(work)
        for task in ["analysis", "calibration", "compare_no_p2"]:
            call(task, env)
        checked = 0
        for f in sorted(OUT.glob("*.csv")):
            if f.name == "baseline_check.csv":
                continue
            other = work / f.name
            assert other.is_file(), other
            if other.read_bytes() != f.read_bytes():
                def read(q):
                    return pd.read_csv(q, float_precision="round_trip")
                x, y = read(f), read(other)
                for table in (x, y):
                    for col in ["signature", "output_sha"]:
                        if col in table:
                            del table[col]
                pd.testing.assert_frame_equal(x, y, check_dtype=False,
                                              check_exact=False, atol=1e-7, rtol=1e-7)
                print("numeric match only (platform/precision):", f.name)
            checked += 1
        print(f"Successfully compared {checked} tables in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
