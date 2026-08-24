"""Core implementation: binned extreme-quantile boundary discovery."""
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
from scipy.optimize import curve_fit


# ----------------------------------------------------------------- families
def f_linear(s, k, b):
    return k * s + b

def f_power(s, k, alpha, a):
    return a + k * np.power(np.maximum(s, 1e-12), alpha)

def f_saturation(s, e, k, b):
    return e * (1 - np.exp(-k * s)) + b

def f_log(s, k, b):
    return k * np.log(1 + np.maximum(s, 0)) + b

def f_sqrt(s, k, b):
    return k * np.sqrt(np.maximum(s, 0)) + b


def _default_families(x, y):
    """Family library with data-adaptive initial guesses and bounds."""
    yspan = float(np.percentile(y, 95) - np.min(y)) or 1.0
    xmax = float(np.max(x)) or 1.0
    k0 = yspan / xmax
    big = max(50.0 * yspan, 50.0)
    return {
        "linear":     (f_linear, [k0, 0.0], ([0, 0], [1e3 * k0, big]), 2),
        "power":      (f_power, [k0, 1.5, 0.0], ([0, 0.1, 0], [1e3 * k0, 5, big]), 3),
        "saturation": (f_saturation, [yspan, 2.0 / xmax, 0.0],
                       ([0, 0, 0], [10 * yspan, 1e3 / xmax, big]), 3),
        "log":        (f_log, [k0, 0.0], ([0, -big], [1e3 * k0, big]), 2),
        "sqrt":       (f_sqrt, [k0, 0.0], ([0, 0], [1e3 * k0, big]), 2),
    }


FAMILIES = {"linear": f_linear, "power": f_power, "saturation": f_saturation,
            "log": f_log, "sqrt": f_sqrt}


# ------------------------------------------------------------------ result
@dataclass
class BoundaryResult:
    family: str
    params: np.ndarray
    tau: float
    bin_x: np.ndarray
    bin_q: np.ndarray
    bin_n: np.ndarray
    r2: float
    adj_r2: float
    bic: float
    bic_table: dict
    validity: float
    tightness: float
    _fn: callable = field(repr=False, default=None)

    def predict(self, x):
        return self._fn(np.asarray(x, dtype=float), *self.params)

    def delta_bic(self):
        """BIC margin of each family relative to the winner."""
        w = self.bic_table[self.family]
        return {k: v - w for k, v in sorted(self.bic_table.items(),
                                            key=lambda kv: kv[1])}

    def __str__(self):
        d = self.delta_bic()
        runner = [k for k in d if k != self.family][0]
        return (f"BoundaryResult(family='{self.family}', "
                f"params={np.round(self.params, 6).tolist()}, "
                f"R2={self.r2:.4f}, adjR2={self.adj_r2:.4f}, "
                f"dBIC to '{runner}'=+{d[runner]:.2f}, "
                f"validity={self.validity:.3f}, tau={self.tau})")


# ------------------------------------------------------------------- fitting
def _bic(y_true, y_pred, p):
    n = len(y_true)
    rss = max(float(np.sum((y_true - y_pred) ** 2)), 1e-12)
    return n * np.log(rss / n) + p * np.log(n)


def _bin_quantiles(x, y, tau, min_bin):
    """One bin per unique x value (designs with discrete conditions).
    For continuous x, pre-bin yourself and pass bin labels as x."""
    by = defaultdict(list)
    for xi, yi in zip(x, y):
        by[float(xi)].append(yi)
    bx, bq, bn = [], [], []
    for xi in sorted(by):
        arr = np.asarray(by[xi])
        if len(arr) < min_bin:
            continue
        bx.append(xi)
        bq.append(float(np.percentile(arr, tau * 100)))
        bn.append(len(arr))
    return np.array(bx), np.array(bq), np.array(bn)


def discover_boundary(x, y, tau=0.02, families=None, min_bin=50,
                      maxfev=20000):
    """Discover a performance boundary from (condition, performance) data.

    Parameters
    ----------
    x : array-like            operating condition (discrete design values,
                              or pre-binned labels for continuous input)
    y : array-like            performance / cost observations
    tau : float               extreme quantile level (default 0.02)
    families : dict or None   {name: (fn, p0, bounds, n_params)}; default
                              library of five physically motivated families
    min_bin : int             minimum observations required per bin

    Returns
    -------
    BoundaryResult
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    bx, bq, bn = _bin_quantiles(x, y, tau, min_bin)
    if len(bx) < 4:
        raise ValueError(f"only {len(bx)} usable bins; need at least 4")
    fams = families if families is not None else _default_families(bx, bq)

    table, fits = {}, {}
    for name, (fn, p0, bounds, p) in fams.items():
        try:
            popt, _ = curve_fit(fn, bx, bq, p0=p0, bounds=bounds,
                                maxfev=maxfev)
            table[name] = _bic(bq, fn(bx, *popt), p)
            fits[name] = (fn, popt, p)
        except Exception:
            continue
    if not table:
        raise RuntimeError("no family could be fitted")
    best = min(table, key=table.get)
    fn, popt, p = fits[best]

    pred_b = fn(bx, *popt)
    ss_res = float(np.sum((bq - pred_b) ** 2))
    ss_tot = float(np.sum((bq - bq.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    n = len(bx)
    adj = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)
    validity = float(np.mean(y >= fn(x, *popt)))
    tight = float(np.mean(np.abs(pred_b - bq)))
    return BoundaryResult(best, np.asarray(popt), tau, bx, bq, bn,
                          r2, adj, table[best], table, validity, tight,
                          _fn=fn)


def bootstrap_boundary(x, y, groups=None, tau=0.02, n_boot=1000,
                       families=None, min_bin=50, seed=0):
    """Cluster bootstrap of the full discovery pipeline.

    groups : array-like or None
        Cluster label per observation (e.g., episode id). If given,
        whole clusters are resampled within each unique x; if None,
        observations are resampled within each unique x.

    Returns dict with 'selection' frequencies and per-parameter
    percentile CIs conditional on the modal family.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if groups is None:
        groups = np.arange(len(x))
    groups = np.asarray(groups)

    cell = defaultdict(lambda: defaultdict(list))
    for xi, yi, gi in zip(x, y, groups):
        cell[float(xi)][gi].append(yi)
    xs = sorted(cell)

    sel = defaultdict(int)
    params = defaultdict(list)
    for _ in range(n_boot):
        rx, ry = [], []
        for xi in xs:
            gs = list(cell[xi].values())
            idx = rng.integers(0, len(gs), len(gs))
            for i in idx:
                rx.extend([xi] * len(gs[i]))
                ry.extend(gs[i])
        try:
            res = discover_boundary(np.array(rx), np.array(ry), tau=tau,
                                    families=families, min_bin=min_bin,
                                    maxfev=4000)
        except Exception:
            continue
        sel[res.family] += 1
        params[res.family].append(res.params)
    total = sum(sel.values())
    out = {"selection": {k: v / total for k, v in sel.items()},
           "n_effective": total}
    modal = max(sel, key=sel.get)
    arr = np.array(params[modal])
    out["modal_family"] = modal
    out["param_ci"] = {f"p{j}": [float(np.percentile(arr[:, j], 2.5)),
                                 float(np.percentile(arr[:, j], 97.5))]
                       for j in range(arr.shape[1])}
    return out
