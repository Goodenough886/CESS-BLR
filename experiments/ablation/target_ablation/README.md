# Targeted ablation A0–A9

The frozen reference is A0 = `strict_local_clean` with the final
configuration. The variants are:

| ID | Change |
| --- | --- |
| A0 | Frozen reference. |
| A1 | Remove the shared template and its derivative. |
| A2 | Include the current event in the median template (no leave-one-out). |
| A3 | Set the flank background prediction to zero. |
| A4 | Combine A1 and A3. |
| A5 | Remove the fit and projection band limits. |
| A6 | Remove the local-noise gain. |
| A7 | Set the acceptance guard to off. |
| A8 | Use the unbounded `+Slow` negative-control variant. |
| A9 | Disable the second detection pass and rerun. |
| interaction | A0 − A1 − A3 + A4 (template × flank interaction). |

A7 produced 24/24 exact zeros in the 65-pair / 24-donor design: the guard did
not trigger in these inputs. It is reported as inactive, not as evidence for or
against the guard.

## Reproduction

```bash
cd experiments/ablation/target_ablation
python -B -X utf8 reproduce.py
```

`reproduce.py` recomputes 24 tables from the shipped bottom tables. The
complete raw-signal rerun additionally requires the archived public caches
(`--raw`, `--cache`, `--bank`, `--video`). Results are also copied under
`results/target_ablation_20261219/` (paired means, tests, count summaries and
the readable ablation tables).
