"""perfbound: data-driven discovery of performance boundaries.

Discovers an interpretable lower-envelope law from (condition, performance)
observations via per-bin extreme quantiles and BIC model selection, as
described in:

  Jahanshahi & Zhu, "Data-Driven Discovery of Performance Boundaries in
  Robotic Systems through Extreme Quantile Estimation", PLOS ONE (2026).

Quick start:
    import numpy as np
    from perfbound import discover_boundary
    result = discover_boundary(x, y, tau=0.02)
    print(result)                 # selected family, parameters, fit stats
    yhat = result.predict(x_new)  # evaluate the discovered boundary
"""
from .core import (discover_boundary, bootstrap_boundary, BoundaryResult,
                   FAMILIES)

__all__ = ["discover_boundary", "bootstrap_boundary", "BoundaryResult",
           "FAMILIES"]
__version__ = "0.1.0"
