"""Write the frozen final CESS-BLR / CESS-BLR-AT configuration as JSON.

The estimator reads these values from code; the JSON files are a release
record of the exact parameters used for the IEEE Sensors Journal submission.
Run from the repository root:

    python -B -X utf8 configs/freeze_configs.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cess_blr.config import CESSConfig  # noqa: E402
from cess_blr.optimized import optimized_config  # noqa: E402
from cess_blr.strict_local import (  # noqa: E402
    strict_local_profile,
    unbounded_slow_ablation_profile,
)


def main() -> None:
    here = Path(__file__).resolve().parent
    configs = {
        "final_cess_blr_200.json": asdict(optimized_config(200.0)),
        "final_cess_blr_256.json": asdict(optimized_config(256.0)),
        "default_config.json": asdict(CESSConfig()),
        "strict_local_profile.json": strict_local_profile(),
        "unbounded_slow_ablation_profile.json": unbounded_slow_ablation_profile(),
    }
    for name, payload in configs.items():
        (here / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
    readme = (
        "Frozen configuration record for the IEEE Sensors Journal submission.\n\n"
        "- final_cess_blr_200.json / final_cess_blr_256.json: `optimized_config(fs)` used by\n"
        "  `strict_local_clean` and by CESS-BLR-AT.\n"
        "- strict_local_profile.json: within-support refinement profile.\n"
        "- default_config.json: CESSConfig defaults (initial CESS-BLR, 2026-12-12).\n"
        "- unbounded_slow_ablation_profile.json: negative-control +Slow ablation profile.\n\n"
        "CESS-BLR-AT uses the same optimized configuration and strict-local profile; its\n"
        "write-boundary geometry is fixed in `cess_blr_at/boundary.py` (40-ms quiet run,\n"
        "half-height reach with cubic decay, 25% / 50% tail gates).\n"
    )
    (here / "README.md").write_text(readme, encoding="utf-8")
    print("wrote", here)


if __name__ == "__main__":
    main()
