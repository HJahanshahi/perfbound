# Revision analysis scripts — record copy

Every analysis performed for the PLOS ONE revision, as runnable scripts.
All randomness is seeded; numbers match the values used in the revised
manuscript (bootstrap CIs vary in the last digit with replicate count).

## Required local files (project root)
- ii_mbrl_extended_20251223_131638.json     (original tracking data)
- pushing_per_push.csv                      (from export_pushing_csv.py)
- ii_mbrl_prospective_{pilot,A,B,repl}_*.json  (Aug 22 lab session)
- preregistered_predictions.json            (frozen 2026-08-21)

## Run order
1. export_pushing_csv.py        — one-time: per-push CSV from pushing_data/
2. a01_reproduce_boundaries.py  — verify published numbers reproduce
3. a02_cluster_bootstraps.py    — R3 points 3-4 (CIs, selection stability)
4. a03_tau_sensitivity.py       — R3 point 8 (+ alpha(tau) CIs)
5. a04_synthetic_study.py       — R3 point 2 (+ misspecification)
6. a05_frontier_baselines.py    — R3 point 7 (+ extrapolation benchmark)
7. a06_transient_robustness.py  — two-regime analysis, lag law
8. a07_prospective_scorecard.py — P1-P5 scoring of the lab session
9. a08_reproducibility_table.py — Dec-vs-Aug replication table
10. make_all_figures_v2.py      — all manuscript figures 1-8
    (first run ~15-30 min: builds fig_cache/; later runs are seconds)

## Also included
- ii_mbrl_prospective_collect.py — robot collection script (pilot/repl/A/B)
- common.py — shared loaders, families, BIC selection

## Requirements
numpy, scipy, matplotlib, scikit-learn (a05 only), h5py (export only)
