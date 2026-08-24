"""Synthetic demo: recover a known saturation boundary from noisy data."""
import numpy as np
from perfbound import discover_boundary, bootstrap_boundary

rng = np.random.default_rng(0)
speeds = np.array([0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30])
true_boundary = lambda s: 7.74 * (1 - np.exp(-13.27 * s))

x = np.repeat(speeds, 1500)
y = true_boundary(x) + rng.exponential(3.0, size=len(x))   # noise above

res = discover_boundary(x, y, tau=0.02)
print(res)
print("Delta-BIC ladder:", {k: round(v, 2) for k, v in res.delta_bic().items()})
print("Boundary at 0.4 m/s (extrapolated):", round(float(res.predict(0.4)), 3))

boot = bootstrap_boundary(x, y, n_boot=200, seed=1)
print("Bootstrap selection:", boot["selection"])
print("Parameter 95% CIs:", boot["param_ci"])
