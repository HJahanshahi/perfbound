# Data files

Place (or find, if cloned with data) the following files here. All analysis
scripts in `reproduction/` search this folder automatically.

| File | Content | Source |
|---|---|---|
| ii_mbrl_extended_20251223_131638.json | Raw UR10e tracking dataset (72 episodes, Dec 2025) | collected by the authors |
| pushing_per_push.csv | Per-push minimal dataset (40,786 rows) derived from MIT MCube | export_pushing_csv.py over the MCube ABS subset |
| ii_mbrl_prospective_pilot_20260822_152128.json | Prospective validation: pilot | Aug 2026 session |
| ii_mbrl_prospective_A_20260822_152655.json | Prospective validation: Phase A (novel geometries) | Aug 2026 session |
| ii_mbrl_prospective_B_20260822_153045.json | Prospective validation: Phase B (extrapolation) | Aug 2026 session |
| ii_mbrl_prospective_repl_20260822_154802.json | Nine-condition replication | Aug 2026 session |
| robot_real_results.json | Published tracking results (verification target) | results_real_robot/ |
| pushing_real_results.json | Published pushing results (verification target) | results_real_pushing/ |

The raw MCube HDF5 files (~73k pushes) are not redistributed here; see
mcube.mit.edu/push-dataset. `pushing_per_push.csv` is the minimal dataset
sufficient to reproduce every pushing result in the paper.
