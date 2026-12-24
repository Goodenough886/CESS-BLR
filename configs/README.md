Frozen configuration record for the IEEE Sensors Journal submission.

- final_cess_blr_200.json / final_cess_blr_256.json: `optimized_config(fs)` used by
  `strict_local_clean` and by CESS-BLR-AT.
- strict_local_profile.json: within-support refinement profile.
- default_config.json: CESSConfig defaults (initial CESS-BLR, 2026-12-12).
- unbounded_slow_ablation_profile.json: negative-control +Slow ablation profile.

CESS-BLR-AT uses the same optimized configuration and strict-local profile; its
write-boundary geometry is fixed in `cess_blr_at/boundary.py` (40-ms quiet run,
half-height reach with cubic decay, 25% / 50% tail gates).
