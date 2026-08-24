"""
make_publication_figures_real.py
================================
Generate all publication figures from real data.
UPDATED: All fonts doubled so figures remain readable at half display height.
"""

import json
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pathlib import Path

ROBOT_FILE = 'ii_mbrl_extended_20251223_131638.json'
PUSHING_DIR = Path('pushing_data')
ROBOT_RESULTS = Path('results_real_robot') / 'robot_real_results.json'
PUSHING_RESULTS = Path('results_real_pushing') / 'pushing_real_results.json'
OUT = Path('figures_publication')
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.linewidth': 1.0,
    'lines.linewidth': 1.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Color scheme
COL_DATA = '#4A78A8'
COL_BOUNDARY = '#2E7D32'
COL_LINEAR = '#C62828'
COL_ACCENT = '#1565C0'
COL_AMBER = '#EF6C00'


# --- Reviewer-1 option: keep only "(a)"/"(b)" panel letters, drop descriptions.
STRIP_PANEL_TITLES = True

_orig_savefig = plt.savefig
def _strip_titles_current_fig():
    if not STRIP_PANEL_TITLES:
        return
    fig = plt.gcf()
    for ax in fig.axes:
        for loc in ('left', 'center'):
            try:
                t = ax.get_title(loc=loc)
            except Exception:
                continue
            if t.startswith('(') and ')' in t:
                # read the size from the CORRECT title object for this loc
                tobj = {'left': getattr(ax, '_left_title', ax.title),
                        'center': ax.title}[loc]
                size = tobj.get_fontsize()
                if size <= 16:      # fell back to rcParams default -> use big
                    size = 30
                ax.set_title(t[:t.index(')')+1], loc=loc,
                             fontweight='bold', fontsize=size)

def savefig_stripped(*args, **kw):
    _strip_titles_current_fig()
    return _orig_savefig(*args, **kw)
plt.savefig = savefig_stripped



# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_robot_raw():
    with open(ROBOT_FILE, 'r') as f:
        data = json.load(f)
    speeds, errors, targets = [], [], []
    for ep in data['episodes']:
        tgt = ep.get('target_speed', None)
        for t in ep['transitions']:
            s = t['speed_m_s']
            if s < 0.005:
                continue
            speeds.append(s)
            errors.append(t['tracking_error_mm'])
            targets.append(tgt)
    return np.array(speeds), np.array(errors), np.array(targets)


def parse_speed(name):
    if 'v=' not in name:
        return None
    try:
        return float(name.split('v=')[1].split('_')[0])
    except Exception:
        return None


def fvar_from_h5(p):
    try:
        with h5py.File(p, 'r') as f:
            if 'ft_wrench' not in f:
                return None
            ft = np.array(f['ft_wrench'])
            if ft.ndim != 2 or ft.shape[0] < 10 or ft.shape[1] < 3:
                return None
            mag = np.sqrt(ft[:, 1] ** 2 + ft[:, 2] ** 2)
            v = float(np.var(mag))
            return v if np.isfinite(v) and v > 0 else None
    except Exception:
        return None


def load_pushing_raw():
    speeds, fvars = [], []
    for p in PUSHING_DIR.rglob('*.h5'):
        sp = parse_speed(p.name)
        if sp is None or sp <= 0:
            continue
        v = fvar_from_h5(p)
        if v is None:
            continue
        speeds.append(sp)
        fvars.append(v)
    speeds = np.array(speeds)
    fvars = np.array(fvars)
    thr = np.percentile(fvars, 99)
    keep = fvars < thr
    return speeds[keep], fvars[keep]


# ---------------------------------------------------------------------------
# Parametric family functions
# ---------------------------------------------------------------------------
def saturation(s, e_max, k, b):
    return e_max * (1.0 - np.exp(-k * s)) + b

def power_law(s, k, alpha, a):
    return a + k * np.power(np.maximum(s, 1e-9), alpha)

def f_linear(s, k, b):
    return k * s + b

def f_sqrt(s, k, b):
    return k * np.sqrt(np.maximum(s, 0.0)) + b

def f_log(s, k, b):
    return k * np.log(s + 1.0) + b

def f_power(s, k, alpha, a):
    return a + k * np.power(np.maximum(s, 1e-9), alpha)

def _eval_family(name, params, s):
    params = np.asarray(params)
    if name == 'linear':    return f_linear(s, *params)
    if name == 'sqrt':      return f_sqrt(s, *params)
    if name == 'log':       return f_log(s, *params)
    if name == 'power':     return f_power(s, *params)
    if name == 'saturation': return saturation(s, *params)
    raise ValueError(f"Unknown family: {name}")


# ---------------------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------------------
print("Loading robot data...")
robot_speeds, robot_errors, robot_targets = load_robot_raw()
print(f"  {len(robot_speeds)} robot transitions loaded.")

print("Loading robot results JSON...")
with open(ROBOT_RESULTS, 'r') as f:
    robot_res = json.load(f)
robot_bx = np.array(robot_res['boundary_points']['target_speed_m_s'])
robot_by = np.array(robot_res['boundary_points']['p2_error_mm'])
robot_sat_params = np.array(robot_res['fits']['saturation']['params'])
robot_r2 = robot_res['fits']['saturation']['r2']
print(f"  Robot saturation: E_max={robot_sat_params[0]:.3f}, k={robot_sat_params[1]:.3f}, R²={robot_r2:.3f}")

print("Loading pushing data... (this may take a few minutes)")
push_speeds, push_fvars = load_pushing_raw()
print(f"  {len(push_speeds)} pushes loaded.")

print("Loading pushing results JSON...")
with open(PUSHING_RESULTS, 'r') as f:
    push_res = json.load(f)
push_bx = np.array(push_res['boundary_points']['speed_mm_s'])
push_by = np.array(push_res['boundary_points']['p2_force_variance_N2'])
push_pow_params = np.array(push_res['fits']['power']['params'])
push_r2 = push_res['fits']['power']['r2']
print(f"  Pushing power law: k={push_pow_params[0]:.3g}, alpha={push_pow_params[1]:.3f}, a={push_pow_params[2]:.4f}, R²={push_r2:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Graphical abstract (2×2)
# ═══════════════════════════════════════════════════════════════════════════════
def make_figure1():
    fig = plt.figure(figsize=(14 * 2, 10.5 * 2))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22,
                          left=0.07, right=0.97, top=0.96, bottom=0.06)

    title_size = 44
    axlabel_size = 38
    tick_size = 34
    legend_size = 32
    annot_size = 30

    # =====================================================================
    # Panel (a): The problem
    # =====================================================================
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(0)
    sub = rng.choice(len(robot_speeds), size=4000, replace=False)
    ax.scatter(robot_speeds[sub], robot_errors[sub],
               s=50, alpha=0.30, c=COL_DATA, label='Observed data', rasterized=True)

    s_dense = np.linspace(robot_bx.min(), robot_bx.max(), 300)
    y_real = saturation(s_dense, *robot_sat_params)

    k_lin = 65.0
    ax.plot(s_dense, k_lin * s_dense, '--', color=COL_LINEAR,
            linewidth=5.0, label='Linear assumption')
    ax.plot(s_dense, y_real, color='#1A1A1A', linewidth=6.0,
            label='Actual boundary')

    ax.set_xlabel('Operating condition (speed)', fontsize=axlabel_size)
    ax.set_ylabel('Performance metric (error)', fontsize=axlabel_size)
    ax.set_title('(a) The problem', loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0, top=44)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left', fontsize=legend_size, framealpha=0.95)

    # =====================================================================
    # Panel (b): The method
    # =====================================================================
    ax = fig.add_subplot(gs[0, 1])

    rng = np.random.default_rng(1)
    sub = rng.choice(len(robot_speeds), size=3000, replace=False)
    ax.scatter(robot_speeds[sub], robot_errors[sub],
               s=40, alpha=0.20, c=COL_DATA, rasterized=True,
               label='Observed data')

    highlight_target = 0.20
    band_half = 0.012
    ax.axvspan(highlight_target - band_half, highlight_target + band_half,
               color=COL_ACCENT, alpha=0.25, zorder=1, label='Focus bin')

    bin_mask = robot_targets == highlight_target
    bin_errors = robot_errors[bin_mask]
    bin_speeds = robot_speeds[bin_mask]
    sub_b = rng.choice(len(bin_errors), size=min(800, len(bin_errors)), replace=False)
    ax.scatter(bin_speeds[sub_b], bin_errors[sub_b],
               s=36, alpha=0.70, c=COL_ACCENT, zorder=3, edgecolors='none')

    ax.scatter(robot_bx, robot_by, s=250, c=COL_BOUNDARY, marker='s',
               edgecolors='black', linewidth=2.5, zorder=10,
               label='2%ile per bin')

    bin_idx = int(np.argmin(np.abs(robot_bx - highlight_target)))
    ax.scatter([robot_bx[bin_idx]], [robot_by[bin_idx]],
               s=550, facecolors='none', edgecolors=COL_AMBER,
               linewidth=5.0, zorder=11)

    y_fit = saturation(s_dense, *robot_sat_params)
    ax.plot(s_dense, y_fit, color=COL_BOUNDARY, linewidth=5.0,
            label='Parametric fit', zorder=8)

    ax.set_xlabel('Operating condition (speed)', fontsize=axlabel_size)
    ax.set_ylabel('Performance metric (error)', fontsize=axlabel_size)
    ax.set_title('(b) The method', loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0, top=44)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left', fontsize=legend_size, framealpha=0.95)

    # =====================================================================
    # Panel (c): Finding 1 — saturation
    # =====================================================================
    ax = fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(2)
    sub = rng.choice(len(robot_speeds), size=4000, replace=False)
    ax.scatter(robot_speeds[sub], robot_errors[sub],
               s=50, alpha=0.28, c=COL_DATA, rasterized=True,
               label='Robot tracking data')

    s_dense_r = np.linspace(robot_bx.min(), robot_bx.max(), 300)
    y_fit = saturation(s_dense_r, *robot_sat_params)
    ax.plot(s_dense_r, y_fit, color=COL_BOUNDARY, linewidth=6.0,
            label='Discovered saturation')
    ax.fill_between(s_dense_r, 0, y_fit, alpha=0.10, color=COL_BOUNDARY)
    ax.scatter(robot_bx, robot_by, s=200, c=COL_BOUNDARY, marker='s',
               edgecolors='black', linewidth=2.0, zorder=10,
               label='2%ile points')

    e_max = robot_sat_params[0]
    ax.axhline(e_max, color=COL_BOUNDARY, linestyle=':', alpha=0.7, linewidth=3.0)
    ax.text(0.27, e_max + 0.6, f'$E_{{\\max}} = {e_max:.2f}$ mm',
            color=COL_BOUNDARY, fontsize=annot_size, ha='right', va='bottom',
            style='italic')

    ax.set_xlabel('Target speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Tracking error (mm)', fontsize=axlabel_size)
    ax.set_title('(c) Finding 1: transient-envelope saturation',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0, top=44)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left', fontsize=legend_size, framealpha=0.95)

    # =====================================================================
    # Panel (d): Finding 2 — power law
    # =====================================================================
    ax = fig.add_subplot(gs[1, 1])

    y_view_max = 5.0
    visible = push_fvars < y_view_max
    push_speeds_vis = push_speeds[visible]
    push_fvars_vis = push_fvars[visible]

    rng = np.random.default_rng(3)
    sub = rng.choice(len(push_speeds_vis), size=min(4000, len(push_speeds_vis)),
                     replace=False)
    jitter = rng.normal(0, 1.0, size=len(sub)) * np.sqrt(push_speeds_vis[sub]) * 0.3
    jittered_speeds = np.clip(push_speeds_vis[sub] + jitter, 1.0, None)
    ax.scatter(jittered_speeds, push_fvars_vis[sub],
               s=50, alpha=0.30, c=COL_DATA, rasterized=True,
               label='Pushing data')

    s_dense_p = np.linspace(push_bx.min(), push_bx.max(), 300)
    y_fit_p = power_law(s_dense_p, *push_pow_params)
    ax.plot(s_dense_p, y_fit_p, color=COL_LINEAR, linewidth=6.0,
            label='Discovered power law')
    ax.fill_between(s_dense_p, 0, y_fit_p, alpha=0.10, color=COL_LINEAR)
    ax.scatter(push_bx, push_by, s=200, c=COL_LINEAR, marker='s',
               edgecolors='black', linewidth=2.0, zorder=10,
               label='2%ile points')

    ax.set_xlabel('Pushing speed (mm/s)', fontsize=axlabel_size)
    ax.set_ylabel('Force variance (N²)', fontsize=axlabel_size)
    ax.set_title('(d) Finding 2: quasi-static breakdown',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0, top=y_view_max)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left', fontsize=legend_size, framealpha=0.95)

    plt.savefig(OUT / 'fig1_conceptual.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig1_conceptual.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig1_conceptual.{{pdf,png}}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Methodology pipeline (2×2)
# ═══════════════════════════════════════════════════════════════════════════════
def make_figure2():
    # ═══════════════════════════════════════════════════════════════════
    # CONFIGURATION — tune these to adjust layout
    # ═══════════════════════════════════════════════════════════════════
    figw        = 14 * 2       # figure width (inches)
    figh        = 10.5 * 2     # figure height (inches)
    title_size  = 44           # panel title font
    axlabel_size = 38 * 1.3    # axis label font
    tick_size   = 34 * 1.3     # tick number font
    annot_size  = 28 * 1.3     # annotation text font
    # ═══════════════════════════════════════════════════════════════════

    fig = plt.figure(figsize=(figw, figh))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.18,
                          left=0.07, right=0.97, top=0.94, bottom=0.07)

    xmin, xmax = robot_bx.min() - 0.01, robot_bx.max() + 0.02
    ymin, ymax = 0, 42

    rng = np.random.default_rng(7)
    sub = rng.choice(len(robot_speeds), size=4000, replace=False)
    sub_x = robot_speeds[sub]
    sub_y = robot_errors[sub]

    s_dense = np.linspace(robot_bx.min(), robot_bx.max(), 300)

    sorted_targets = np.sort(robot_bx)
    half_widths = np.zeros_like(sorted_targets)
    for i, tgt in enumerate(sorted_targets):
        if i == 0:
            gap = sorted_targets[1] - tgt
        elif i == len(sorted_targets) - 1:
            gap = tgt - sorted_targets[-2]
        else:
            gap = min(sorted_targets[i + 1] - tgt, tgt - sorted_targets[i - 1])
        half_widths[i] = gap * 0.25
    bin_widths = dict(zip(sorted_targets.tolist(), half_widths.tolist()))

    # (a) Observe
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(sub_x, sub_y, s=30, alpha=0.25, c=COL_DATA, rasterized=True)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Error (mm)', fontsize=axlabel_size)
    ax.set_title('(a) Observe', loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.grid(True, alpha=0.25)

    # (b) Bin
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(sub_x, sub_y, s=30, alpha=0.12, c=COL_DATA, rasterized=True)
    for tgt in robot_bx:
        h = bin_widths[float(tgt)]
        ax.axvspan(tgt - h, tgt + h, color=COL_ACCENT, alpha=0.30, zorder=1)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Error (mm)', fontsize=axlabel_size)
    ax.set_title('(b) Bin', loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.grid(True, alpha=0.25)

    # (c) Estimate boundary
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(sub_x, sub_y, s=30, alpha=0.10, c=COL_DATA, rasterized=True)
    for tgt in robot_bx:
        h = bin_widths[float(tgt)]
        ax.axvspan(tgt - h, tgt + h, color=COL_ACCENT, alpha=0.15, zorder=1)
    ax.scatter(robot_bx, robot_by, s=200, c=COL_BOUNDARY, marker='s',
               edgecolors='black', linewidth=2.0, zorder=10)
    ax.plot(robot_bx, robot_by, color=COL_BOUNDARY, linewidth=2.0,
            alpha=0.45, linestyle='-', zorder=8)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Error (mm)', fontsize=axlabel_size)
    ax.set_title('(c) Estimate boundary',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.grid(True, alpha=0.25)

    # (d) Select model
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(sub_x, sub_y, s=30, alpha=0.08, c=COL_DATA, rasterized=True)

    fits_all = robot_res['fits']
    family_order = ['linear', 'sqrt', 'log', 'power']
    for name in family_order:
        params = fits_all[name]['params']
        y = _eval_family(name, params, s_dense)
        ax.plot(s_dense, y, color='#999999', linewidth=2.5,
                linestyle='--', alpha=0.55, zorder=4)

    y_fit = saturation(s_dense, *robot_sat_params)
    ax.plot(s_dense, y_fit, color=COL_BOUNDARY, linewidth=5.0, zorder=8)
    ax.fill_between(s_dense, 0, y_fit, alpha=0.10, color=COL_BOUNDARY)
    ax.scatter(robot_bx, robot_by, s=180, c=COL_BOUNDARY, marker='s',
               edgecolors='black', linewidth=1.5, zorder=10)

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Error (mm)', fontsize=axlabel_size)
    ax.set_title('(d) Select model',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.grid(True, alpha=0.25)

    ax.text(0.04, 0.96,
            'BIC selects saturation\n(others shown dashed)',
            transform=ax.transAxes, ha='left', va='top',
            fontsize=annot_size, style='italic', color=COL_BOUNDARY,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor=COL_BOUNDARY, alpha=0.95, linewidth=1.5))

    plt.savefig(OUT / 'fig1_methodology.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig1_methodology.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig1_methodology.{{pdf,png}}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Robot tracking diagnostic (1×2)
# ═══════════════════════════════════════════════════════════════════════════════
def make_figure3():
    # ═══════════════════════════════════════════════════════════════════
    # CONFIGURATION — tune these to adjust layout
    # ═══════════════════════════════════════════════════════════════════
    figw        = 14 * 2       # figure width (inches)
    figh        = 6 * 2        # figure height (inches)
    title_size  = 44           # panel title font
    axlabel_size = 38 * 1.3    # axis label font
    tick_size   = 34 * 1.3     # tick number font
    legend_size = 30 * 1.3     # shared legend font
    annot_size  = 32           # ΔBIC value labels
    thresh_size = 28 * 1.3     # threshold zone labels (weak/positive/strong/decisive)
    legend_y    = -0.2         # legend vertical position (more negative = lower)
    legend_ncol = 3            # legend columns
    rect_bot    = 0.12         # bottom margin for tight_layout
    # ═══════════════════════════════════════════════════════════════════

    fig = plt.figure(figsize=(figw, figh))
    gs = fig.add_gridspec(1, 2, wspace=0.22,
                          left=0.06, right=0.98, top=0.93, bottom=0.16)

    fits_all = robot_res['fits']
    family_order = ['linear', 'sqrt', 'log', 'power', 'saturation']
    family_labels = {
        'linear': 'Linear', 'sqrt': 'Square root', 'log': 'Logarithmic',
        'power': 'Power law', 'saturation': 'Saturation',
    }
    family_colors = {
        'linear': '#9E9E9E', 'sqrt': '#1565C0', 'log': '#EF6C00',
        'power': '#7B1FA2', 'saturation': '#2E7D32',
    }

    s_dense = np.linspace(robot_bx.min(), robot_bx.max(), 300)
    bic_selected = robot_res['bic_selected']

    # Panel (a)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(robot_bx, robot_by, s=250, c='black', marker='s',
               edgecolors='white', linewidth=2.5, zorder=10,
               label='Per-target 2%ile')
    for name in family_order:
        params = fits_all[name]['params']
        y = _eval_family(name, params, s_dense)
        is_winner = (name == bic_selected)
        lw = 6.0 if is_winner else 3.0
        ls = '-' if is_winner else '--'
        r2 = fits_all[name]['r2']
        label = f"{family_labels[name]} (R²={r2:.3f})"
        ax.plot(s_dense, y, color=family_colors[name],
                linewidth=lw, linestyle=ls, label=label, zorder=5)

    ax.set_xlabel('Target speed (m/s)', fontsize=axlabel_size)
    ax.set_ylabel('Tracking error (mm)', fontsize=axlabel_size)
    ax.set_title('(a) Candidate parametric families',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

    # Panel (b)
    ax = fig.add_subplot(gs[0, 1])
    bic_values = np.array([fits_all[name]['bic'] for name in family_order])
    colors = [family_colors[name] for name in family_order]
    labels = [family_labels[name] for name in family_order]
    bic_winner = fits_all[bic_selected]['bic']
    delta_bic = bic_values - bic_winner
    order = np.argsort(delta_bic)
    delta_s = delta_bic[order]
    colors_s = [colors[i] for i in order]
    labels_s = [labels[i] for i in order]
    n = len(delta_s)
    xmin = -0.5; xmax = n - 0.5
    ymax_plot = max(delta_s.max() + 2.0, 14.0)

    band_colors = ['#F5F5F5', '#EEEEEE', '#E0E0E0', '#D0D0D0']
    band_edges = [0, 2, 6, 10, ymax_plot]
    for i in range(len(band_edges) - 1):
        ax.axhspan(band_edges[i], band_edges[i + 1],
                   color=band_colors[i], alpha=0.7, zorder=0)
    for thr in [2, 6, 10]:
        ax.axhline(thr, color='#666666', linestyle=':', linewidth=2.0,
                   alpha=0.7, zorder=1)
    for i, (val, col) in enumerate(zip(delta_s, colors_s)):
        ax.plot([i, i], [0, val], color=col, linewidth=5.0, zorder=3)
    ax.scatter(range(n), delta_s, s=500, c=colors_s,
               edgecolors='black', linewidth=2.5, zorder=10)
    winner_label = family_labels[bic_selected]
    winner_idx = labels_s.index(winner_label)
    ax.scatter([winner_idx], [delta_s[winner_idx]], s=1100, marker='*',
               c=family_colors[bic_selected], edgecolors='black',
               linewidth=2.5, zorder=11)
    for i, val in enumerate(delta_s):
        ax.text(i, val + ymax_plot * 0.025, f'{val:+.2f}',
                ha='center', va='bottom',
                fontsize=annot_size, fontweight='bold')
    threshold_labels = [
        (1.0, 'weak'), (4.0, 'positive'), (8.0, 'strong'),
        ((10.0 + ymax_plot) / 2, 'decisive'),
    ]
    for y_pos, txt in threshold_labels:
        ax.text(xmax + 0.15, y_pos, txt, fontsize=thresh_size, va='center',
                color='#444444', style='italic', ha='left')
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels_s, rotation=20, ha='right')
    ax.set_ylabel(r'$\Delta$BIC vs. winner', fontsize=axlabel_size)
    ax.set_title('(b) Evidence against alternatives',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_xlim(xmin, xmax + 1.6)
    ax.set_ylim(-1.0, ymax_plot)
    ax.grid(True, alpha=0.25, axis='y')
    ax.axhline(0, color='black', linewidth=1.5, alpha=0.6)

    # Shared legend below BOTH panels using fig.legend
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(0.5, legend_y), ncol=legend_ncol,
               fontsize=legend_size, framealpha=0.95, frameon=True,
               edgecolor='0.7', columnspacing=1.5)

    fig.tight_layout(rect=[0, rect_bot, 1, 1])
    plt.savefig(OUT / 'fig2_robot_diagnostic.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig2_robot_diagnostic.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig2_robot_diagnostic.{{pdf,png}}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Pushing diagnostic (1×2)
# ═══════════════════════════════════════════════════════════════════════════════
def make_figure4():
    # ═══════════════════════════════════════════════════════════════════
    # CONFIGURATION — tune these to adjust layout
    # ═══════════════════════════════════════════════════════════════════
    figw        = 14 * 2       # figure width (inches)
    figh        = 6 * 2        # figure height (inches)
    title_size  = 44           # panel title font
    axlabel_size = 38*1.3          # axis label font
    tick_size   = 34*1.3           # tick number font
    legend_size = 30*1.3           # shared legend font
    annot_size  = 32           # ΔBIC value labels
    thresh_size = 28*1.3           # threshold zone labels (weak/positive/strong/decisive)
    inset_title = 22*1.3           # inset text font
    inset_label = 24*1.3           # inset axis label font
    inset_tick  = 22*1.3           # inset tick font
    legend_y    = -0.2        # legend vertical position (more negative = lower)
    legend_ncol = 3            # legend columns
    rect_bot    = 0.12         # bottom margin for tight_layout
    # ═══════════════════════════════════════════════════════════════════

    fig = plt.figure(figsize=(figw, figh))
    gs = fig.add_gridspec(1, 2, wspace=0.22,
                          left=0.06, right=0.98, top=0.93, bottom=0.16)

    fits_all = push_res['fits']
    family_order = ['linear', 'sqrt', 'log', 'power', 'saturation']
    family_labels = {
        'linear': 'Linear', 'sqrt': 'Square root', 'log': 'Logarithmic',
        'power': 'Power law', 'saturation': 'Saturation',
    }
    family_colors = {
        'linear': '#9E9E9E', 'sqrt': '#1565C0', 'log': '#EF6C00',
        'power': '#C62828', 'saturation': '#2E7D32',
    }

    s_dense = np.linspace(push_bx.min(), push_bx.max(), 300)
    bic_selected = push_res['bic_selected']

    # Panel (a)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(push_bx, push_by, s=250, c='black', marker='s',
               edgecolors='white', linewidth=2.5, zorder=10,
               label='Per-speed 2%ile')
    for name in family_order:
        params = fits_all[name]['params']
        y = _eval_family(name, params, s_dense)
        is_winner = (name == bic_selected)
        lw = 6.0 if is_winner else 3.0
        ls = '-' if is_winner else '--'
        r2 = fits_all[name]['r2']
        label = f"{family_labels[name]} (R²={r2:.3f})"
        ax.plot(s_dense, y, color=family_colors[name],
                linewidth=lw, linestyle=ls, label=label, zorder=5)

    ax.set_xlabel('Pushing speed (mm/s)', fontsize=axlabel_size)
    ax.set_ylabel('Force variance (N²)', fontsize=axlabel_size)
    ax.set_title('(a) Candidate parametric families',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

    # Log-log inset
    ax_inset = ax.inset_axes([0.14, 0.52, 0.42, 0.42])
    pos_mask_pts = push_by > 0
    ax_inset.loglog(push_bx[pos_mask_pts], push_by[pos_mask_pts], 's',
                    color='black', markeredgecolor='white',
                    markersize=14, zorder=10)
    y_pow = _eval_family('power', fits_all['power']['params'], s_dense)
    pos_mask_curve = y_pow > 0
    ax_inset.loglog(s_dense[pos_mask_curve], y_pow[pos_mask_curve],
                    color=family_colors['power'], linewidth=5.0)
    ax_inset.set_xlabel('Speed (mm/s)', fontsize=inset_label)
    ax_inset.set_ylabel('Force var (N²)', fontsize=inset_label)
    ax_inset.tick_params(axis='both', labelsize=inset_tick)
    ax_inset.grid(True, alpha=0.3, which='both')
    for spine in ax_inset.spines.values():
        spine.set_edgecolor('#555555'); spine.set_linewidth(1.5)
    ax_inset.set_facecolor('white')
    ax_inset.patch.set_alpha(0.95)
    ax_inset.text(0.04, 0.96, 'Log–log:\npower law is linear',
                  transform=ax_inset.transAxes, ha='left', va='top',
                  fontsize=inset_title, style='italic', color='#444444',
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='#999999', alpha=0.9, linewidth=1.0))

    # Panel (b)
    ax = fig.add_subplot(gs[0, 1])
    bic_values = np.array([fits_all[name]['bic'] for name in family_order])
    colors = [family_colors[name] for name in family_order]
    labels = [family_labels[name] for name in family_order]
    bic_winner = fits_all[bic_selected]['bic']
    delta_bic = bic_values - bic_winner
    order = np.argsort(delta_bic)
    delta_s = delta_bic[order]
    colors_s = [colors[i] for i in order]
    labels_s = [labels[i] for i in order]
    n = len(delta_s)
    xmin = -0.5; xmax = n - 0.5
    ymax_plot = max(delta_s.max() + 4.0, 14.0)

    band_colors = ['#F5F5F5', '#EEEEEE', '#E0E0E0', '#D0D0D0']
    band_edges = [0, 2, 6, 10, ymax_plot]
    for i in range(len(band_edges) - 1):
        ax.axhspan(band_edges[i], band_edges[i + 1],
                   color=band_colors[i], alpha=0.7, zorder=0)
    for thr in [2, 6, 10]:
        ax.axhline(thr, color='#666666', linestyle=':', linewidth=2.0,
                   alpha=0.7, zorder=1)
    for i, (val, col) in enumerate(zip(delta_s, colors_s)):
        ax.plot([i, i], [0, val], color=col, linewidth=5.0, zorder=3)
    ax.scatter(range(n), delta_s, s=500, c=colors_s,
               edgecolors='black', linewidth=2.5, zorder=10)
    winner_label = family_labels[bic_selected]
    winner_idx = labels_s.index(winner_label)
    ax.scatter([winner_idx], [delta_s[winner_idx]], s=1100, marker='*',
               c=family_colors[bic_selected], edgecolors='black',
               linewidth=2.5, zorder=11)
    for i, val in enumerate(delta_s):
        ax.text(i, val + ymax_plot * 0.025, f'{val:+.2f}',
                ha='center', va='bottom',
                fontsize=annot_size, fontweight='bold')
    threshold_labels = [
        (1.0, 'weak'), (4.0, 'positive'), (8.0, 'strong'),
        ((10.0 + ymax_plot) / 2, 'decisive'),
    ]
    for y_pos, txt in threshold_labels:
        ax.text(xmax + 0.15, y_pos, txt, fontsize=thresh_size, va='center',
                color='#444444', style='italic', ha='left')
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels_s, rotation=20, ha='right')
    ax.set_ylabel(r'$\Delta$BIC vs. winner', fontsize=axlabel_size)
    ax.set_title('(b) Evidence against alternatives',
                 loc='left', fontweight='bold', fontsize=title_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_xlim(xmin, xmax + 1.6)
    ax.set_ylim(-1.0, ymax_plot)
    ax.grid(True, alpha=0.25, axis='y')
    ax.axhline(0, color='black', linewidth=1.5, alpha=0.6)

    # Shared legend below BOTH panels using fig.legend
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(0.5, legend_y), ncol=legend_ncol,
               fontsize=legend_size, framealpha=0.95, frameon=True,
               edgecolor='0.7', columnspacing=1.5)

    fig.tight_layout(rect=[0, rect_bot, 1, 1])
    plt.savefig(OUT / 'fig3_pushing_diagnostic.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig3_pushing_diagnostic.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig3_pushing_diagnostic.{{pdf,png}}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Normalized comparison (the punchline)
# ═══════════════════════════════════════════════════════════════════════════════
def make_figure5():
    fig = plt.figure(figsize=(8 * 2, 7 * 2))
    ax = fig.add_subplot(111)

    title_size = 40
    axlabel_size = 36
    tick_size = 30
    annot_size = 26
    legend_size = 24

    s_robot_dense = np.linspace(robot_bx.min(), robot_bx.max(), 300)
    y_robot_dense = saturation(s_robot_dense, *robot_sat_params)
    rx = (s_robot_dense - robot_bx.min()) / (robot_bx.max() - robot_bx.min())
    ry = (y_robot_dense - y_robot_dense.min()) / (y_robot_dense.max() - y_robot_dense.min())

    s_push_dense = np.linspace(push_bx.min(), push_bx.max(), 300)
    y_push_dense = power_law(s_push_dense, *push_pow_params)
    px = (s_push_dense - push_bx.min()) / (push_bx.max() - push_bx.min())
    py = (y_push_dense - y_push_dense.min()) / (y_push_dense.max() - y_push_dense.min())

    rx_pts = (robot_bx - robot_bx.min()) / (robot_bx.max() - robot_bx.min())
    ry_pts = (robot_by - robot_by.min()) / (robot_by.max() - robot_by.min())
    px_pts = (push_bx - push_bx.min()) / (push_bx.max() - push_bx.min())
    py_pts = (push_by - push_by.min()) / (push_by.max() - push_by.min())

    ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=4.0, alpha=0.6,
            label='Linear assumption')
    ax.plot(rx, ry, color=COL_BOUNDARY, linewidth=8.0,
            label=f'Robot — saturation (R²={robot_r2:.3f})')
    ax.scatter(rx_pts, ry_pts, s=350, c=COL_BOUNDARY, marker='o',
               edgecolors='black', linewidth=2.5, zorder=10)
    ax.plot(px, py, color=COL_LINEAR, linewidth=8.0,
            label=f'Pushing — power law α={push_pow_params[1]:.2f} (R²={push_r2:.3f})')
    ax.scatter(px_pts, py_pts, s=350, c=COL_LINEAR, marker='s',
               edgecolors='black', linewidth=2.5, zorder=10)

    x_shade = np.linspace(0, 1, 100)
    ax.fill_between(x_shade, x_shade, 1.05, color=COL_BOUNDARY, alpha=0.06)
    ax.fill_between(x_shade, -0.05, x_shade, color=COL_LINEAR, alpha=0.06)

    ax.annotate('Diminishing returns\n(transient-regime envelope)',
                xy=(0.25, 0.92), fontsize=annot_size, color=COL_BOUNDARY,
                style='italic', ha='center')
    ax.annotate('Accelerating difficulty\n(quasi-static breakdown)',
                xy=(0.75, 0.15), fontsize=annot_size, color=COL_LINEAR,
                style='italic', ha='center')

    ax.set_xlabel('Normalized speed', fontsize=axlabel_size)
    ax.set_ylabel('Normalized boundary value', fontsize=axlabel_size)
    ax.tick_params(axis='both', labelsize=tick_size)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.25)
    ax.set_aspect('equal')

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='upper center',
              bbox_to_anchor=(0.5, -0.12), ncol=1,
              fontsize=legend_size, framealpha=0.95, frameon=True,
              edgecolor='0.7', columnspacing=1.5)

    plt.tight_layout(rect=[0, 0.10, 1, 1])
    plt.savefig(OUT / 'fig4_normalized_comparison.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig4_normalized_comparison.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig4_normalized_comparison.{{pdf,png}}")
    plt.close()




# ---------------------------------------------------------------------------
# FIGURE 6 — Methodology block diagram (replaces the previous 2x2 graphical
# abstract; aligns with KBS convention of opening with a pipeline overview)
# ---------------------------------------------------------------------------
def make_figure6():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Colors echoing the rest of the paper's palette
    BOX_FILL   = '#E8F1F8'   # light blue, like a soft accent
    BOX_EDGE   = '#1565C0'   # deeper blue
    EMPH_FILL  = '#E8F5E9'   # soft green
    EMPH_EDGE  = '#2E7D32'   # green
    OUT_FILL   = '#FFEBEE'   # soft red/pink
    OUT_EDGE   = '#C62828'   # red
    ARROW_COL  = '#444444'

    label_size = 16
    sub_size   = 12

    def draw_box(ax, cx, cy, w, h, title, subtitle, fill, edge):
        bbox = FancyBboxPatch(
            (cx - w/2, cy - h/2), w, h,
            boxstyle='round,pad=0.05,rounding_size=0.18',
            linewidth=2.0, facecolor=fill, edgecolor=edge, zorder=3,
        )
        ax.add_patch(bbox)
        ax.text(cx, cy + 0.22, title, ha='center', va='center',
                fontsize=label_size, fontweight='bold', color=edge, zorder=4)
        ax.text(cx, cy - 0.32, subtitle, ha='center', va='center',
                fontsize=sub_size, color='#1A1A1A', zorder=4)

    def draw_arrow(ax, x1, y1, x2, y2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='-|>', mutation_scale=22,
            linewidth=2.0, color=ARROW_COL, zorder=2,
        )
        ax.add_patch(arr)

    # Box geometry: five stages arranged horizontally, centered at y = 3.5
    box_w, box_h = 2.3, 1.5
    y_main = 3.5
    centers_x = [1.4, 4.2, 7.0, 9.8, 12.6]

    # Stage 1: Data collection (blue)
    draw_box(ax, centers_x[0], y_main, box_w, box_h,
             'Data collection',
             r'$\{(X_i, Y_i)\}_{i=1}^{n}$',
             BOX_FILL, BOX_EDGE)

    # Stage 2: Binning (blue)
    draw_box(ax, centers_x[1], y_main, box_w, box_h,
             'Binning',
             r'partition $X$ into $\mathcal{B}_1, \dots, \mathcal{B}_B$',
             BOX_FILL, BOX_EDGE)

    # Stage 3: Per-bin quantile (blue)
    draw_box(ax, centers_x[2], y_main, box_w, box_h,
             'Quantile estimation',
             r'$\hat{q}_{\tau, b}$ per bin',
             BOX_FILL, BOX_EDGE)

    # Stage 4: Parametric fitting (blue)
    draw_box(ax, centers_x[3], y_main, box_w, box_h,
             'Parametric fitting',
             r'fit $\mathcal{F}_1, \dots, \mathcal{F}_K$',
             BOX_FILL, BOX_EDGE)

    # Stage 5: BIC model selection (green, emphasized)
    draw_box(ax, centers_x[4], y_main, box_w, box_h,
             'Model selection',
             r'$\arg\min_k \mathrm{BIC}_k$',
             EMPH_FILL, EMPH_EDGE)

    # Arrows between adjacent stages
    for i in range(len(centers_x) - 1):
        draw_arrow(ax,
                   centers_x[i] + box_w/2 + 0.05, y_main,
                   centers_x[i+1] - box_w/2 - 0.05, y_main)

    # Output block below the final stage
    out_cx = centers_x[4]
    out_cy = 1.2
    draw_box(ax, out_cx, out_cy, box_w + 0.4, 1.3,
             'Discovered boundary',
             r'$\hat{f}_\tau(x) = f(x; \hat{\theta})$',
             OUT_FILL, OUT_EDGE)

    # Arrow from model selection to output
    draw_arrow(ax,
               centers_x[4], y_main - box_h/2 - 0.05,
               out_cx, out_cy + 0.65 + 0.05)

    # Input label at far left
    ax.text(centers_x[0] - box_w/2 - 0.6, y_main, 'Input',
            ha='right', va='center',
            fontsize=label_size, fontweight='bold', color='#444444',
            style='italic')
    draw_arrow(ax,
               centers_x[0] - box_w/2 - 0.5, y_main,
               centers_x[0] - box_w/2 - 0.05, y_main)

    # Output label at right
    ax.text(out_cx + box_w/2 + 0.6, out_cy, 'Output',
            ha='left', va='center',
            fontsize=label_size, fontweight='bold', color='#444444',
            style='italic')
    draw_arrow(ax,
               out_cx + box_w/2 + 0.05, out_cy,
               out_cx + box_w/2 + 0.5, out_cy)

    plt.savefig(OUT / 'fig6_pipeline.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT / 'fig6_pipeline.png', bbox_inches='tight', facecolor='white', dpi=300)
    print(f"  Wrote: {OUT}/fig6_pipeline.{{pdf,png}}")
    plt.close()

# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
print("\nGenerating figures...")
# make_figure1()  # conceptual figure, not in manuscript
make_figure2()
make_figure3()
make_figure4()
make_figure5()
# make_figure6()  # pipeline schematic, not in manuscript
print("\nAll figures written to:", OUT.resolve())

# ===========================================================================
# NEW FIGURES 5-8 (revision) — appended to the original script, same style.
# Computation-heavy inputs (bootstraps, synthetic grids) are cached in
# fig_cache/ as .npz on first run; delete the cache to force recomputation.
# Full first run takes roughly 15-30 minutes; later runs are seconds.
# ===========================================================================
from scipy.optimize import curve_fit
from collections import defaultdict
import glob as _glob

CACHE = Path('fig_cache'); CACHE.mkdir(exist_ok=True)
RNG_SEED = 2026

# Doubled fonts, consistent with the original figures
F_AXLABEL = 38 * 1.3; F_TICK = 34 * 1.3; F_LEGEND = 30 * 1.3; F_PANEL = 44; F_ANNOT = 32

FAM5 = {
 'linear':     (f_linear, [10,0],   ([0,0],[200,50]),    2),
 'power':      (f_power,  [10,1,0], ([0,0.1,0],[200,5,50]), 3),
 'saturation': (lambda s,e,k,b: e*(1-np.exp(-k*s))+b, [7,15,0], ([0,0,0],[50,200,50]), 3),
 'log':        (f_log,    [10,0],   ([0,-50],[200,50]),  2),
 'sqrt':       (f_sqrt,   [10,0],   ([0,0],[200,50]),    2),
}
def _bic(yt, yp, p):
    n = len(yt); rss = max(np.sum((yt-yp)**2), 1e-12)
    return n*np.log(rss/n) + p*np.log(n)

def _select(bx, by, fams=FAM5, maxfev=3000):
    best = (None, np.inf, None, None)
    for name,(fn,p0,bounds,p) in fams.items():
        try:
            popt,_ = curve_fit(fn, bx, by, p0=p0, bounds=bounds, maxfev=maxfev)
            v = _bic(by, fn(bx,*popt), p)
            if v < best[1]: best = (name, v, popt, fn)
        except Exception:
            pass
    return best

def _robot_episodes():
    data = json.load(open(ROBOT_FILE))
    by_t, cells = defaultdict(list), defaultdict(list)
    for ep in data['episodes']:
        errs = np.array([t['tracking_error_mm'] for t in ep['transitions']
                         if t['speed_m_s'] >= 0.005])
        by_t[ep['target_speed']].append(errs)
        cells[(ep['target_speed'], ep['trajectory_type'])].append(errs)
    return by_t, cells

def _robot_boundary(trim=0.0):
    data = json.load(open(ROBOT_FILE))
    eb = defaultdict(list)
    for ep in data['episodes']:
        tr = [t for t in ep['transitions'] if t['speed_m_s'] >= 0.005]
        eb[ep['target_speed']].extend(t['tracking_error_mm']
                                      for t in tr[int(len(tr)*trim):])
    bx = np.array(sorted(eb)); by = np.array([np.percentile(eb[s],2) for s in bx])
    return bx, by

def _pushing_cells():
    """Per-(shape,speed) force-variance arrays from pushing_per_push.csv
    (export_pushing_csv.py creates it) after the 99th-percentile filter."""
    import csv, re as _re
    rows = []
    with open('pushing_per_push.csv') as f:
        for r in csv.DictReader(f):
            m = _re.match(r'motion_surface=\w+_shape=(\w+)_a=', r['filename'])
            rows.append((m.group(1) if m else '?', float(r['speed_mm_s']),
                         float(r['force_variance_N2'])))
    fv = np.array([r[2] for r in rows]); thr = np.percentile(fv, 99)
    rows = [r for r in rows if r[2] < thr]
    cell = defaultdict(list)
    for sh, sp, v in rows: cell[(sh, sp)].append(v)
    return {k: np.array(v) for k, v in cell.items()}

def _prospective(phase):
    files = sorted(_glob.glob(f'ii_mbrl_prospective_{phase}_*.json'))
    assert files, f'missing ii_mbrl_prospective_{phase}_*.json'
    return json.load(open(files[-1]))

def _p2_by(src, trim=0.0):
    out = defaultdict(list)
    for ep in src['episodes']:
        tr = [t for t in ep['transitions'] if t['speed_m_s'] >= 0.005]
        out[(ep['trajectory_type'], ep['target_speed'])].extend(
            t['tracking_error_mm'] for t in tr[int(len(tr)*trim):])
    return {k: np.percentile(v, 2) for k, v in out.items()}


# ------------------------------------------------------------------ caches
def cache_bootstraps():
    f = CACHE/'boot.npz'
    if f.exists(): return np.load(f, allow_pickle=True)
    rng = np.random.default_rng(RNG_SEED)
    by_t, cells = _robot_episodes()
    targets = sorted(by_t); types = sorted(set(k[1] for k in cells))
    emax = []; sel = defaultdict(int); sel_strat = defaultdict(int)
    for b in range(1500):
        bx, by = [], []
        for tgt in targets:
            eps = by_t[tgt]; idx = rng.integers(0, len(eps), len(eps))
            bx.append(tgt); by.append(np.percentile(np.concatenate([eps[i] for i in idx]), 2))
        name,_,popt,_ = _select(np.array(bx), np.array(by))
        sel[name] += 1
        if name == 'saturation': emax.append(popt[0]+popt[2])
    for b in range(600):
        bx, by = [], []
        for tgt in targets:
            pooled = []
            for ty in types:
                eps = cells[(tgt,ty)]; idx = rng.integers(0, len(eps), len(eps))
                pooled.extend(eps[i] for i in idx)
            bx.append(tgt); by.append(np.percentile(np.concatenate(pooled), 2))
        name,_,_,_ = _select(np.array(bx), np.array(by))
        sel_strat[name] += 1
    cell = _pushing_cells()
    shapes = sorted(set(k[0] for k in cell)); speeds = sorted(set(k[1] for k in cell))
    pooled = {sp: np.concatenate([cell[(sh,sp)] for sh in shapes]) for sp in speeds}
    fpow = lambda s,k,a,c: c + k*np.power(np.maximum(s,1e-9),a)
    def alph(by):
        p,_ = curve_fit(fpow, np.array(speeds), np.array(by), p0=[1e-5,1.5,0],
                        bounds=([0,0.1,0],[1e2,5,50]), maxfev=3000)
        return p[1]
    al_push, al_shape = [], []
    for b in range(700):
        try: al_push.append(alph([np.percentile(pooled[sp][rng.integers(0,len(pooled[sp]),len(pooled[sp]))],2) for sp in speeds]))
        except Exception: pass
    for b in range(500):
        ch = [shapes[i] for i in rng.integers(0, len(shapes), len(shapes))]
        try: al_shape.append(alph([np.percentile(np.concatenate([cell[(sh,sp)] for sh in ch]),2) for sp in speeds]))
        except Exception: pass
    al_tau = {}
    for tau in (0.005, 0.01, 0.02, 0.05):
        arr = []
        for b in range(400):
            try: arr.append(alph([np.percentile(pooled[sp][rng.integers(0,len(pooled[sp]),len(pooled[sp]))],tau*100) for sp in speeds]))
            except Exception: pass
        al_tau[tau] = np.array(arr)
    np.savez(f, emax=np.array(emax), al_push=np.array(al_push),
             al_shape=np.array(al_shape),
             sel_names=list(sel), sel_counts=list(sel.values()), N=1500,
             strat_names=list(sel_strat), strat_counts=list(sel_strat.values()),
             **{f'al_tau_{t}': v for t, v in al_tau.items()})
    return np.load(f, allow_pickle=True)

def cache_synth():
    f = CACHE/'synth.npz'
    if f.exists(): return np.load(f)
    rng = np.random.default_rng(31)
    TR = {'saturation': lambda x: 7.74*(1-np.exp(-13.27*x)),
          'power':      lambda x: 1.0 + 40.0*np.power(x,2.0),
          'linear':     lambda x: 17.8*x+3.1,
          'log':        lambda x: 21.0*np.log(1+x)+2.9,
          'sqrt':       lambda x: 14.0*np.sqrt(x)+0.65}
    Bg=[4,6,8,10,16]; Ng=[50,150,500,2000]; acc={}
    for tn, ft in TR.items():
        g = np.zeros((len(Ng), len(Bg)))
        for i,nb in enumerate(Ng):
            for j,B in enumerate(Bg):
                xs = np.linspace(0.03,0.30,B); c=0
                for r in range(50):
                    by = np.array([np.percentile(ft(x)+rng.exponential(3.0,nb),2) for x in xs])
                    if _select(xs, by, maxfev=2000)[0] == tn: c += 1
                g[i,j] = c/50
        acc[tn] = g
    np.savez(f, easy=(acc['saturation']+acc['power'])/2,
             hard=(acc['linear']+acc['log']+acc['sqrt'])/3,
             B_grid=Bg, NB_grid=Ng)
    return np.load(f)


# ------------------------------------------------------------------ figures
def make_figure7_two_regime():
    bx, by0 = _robot_boundary(0.0); _, by10 = _robot_boundary(0.10)
    fsat = lambda s,e,k,b: e*(1-np.exp(-k*s))+b
    flag = lambda s,t: t*s
    p_sat,_ = curve_fit(fsat, bx, by0, p0=[7,15,0], bounds=([0,0,0],[50,200,50]))
    p_lag,_ = curve_fit(flag, bx, by10, p0=[60])
    xg = np.linspace(0.02, 0.42, 300)
    B = _prospective('B')
    obs0, obs10 = defaultdict(list), defaultdict(list)
    for ep in B['episodes']:
        if ep['trajectory_type'] not in ('square','circle','figure8'): continue
        tr = [t for t in ep['transitions'] if t['speed_m_s'] >= 0.005]
        obs0[ep['target_speed']].extend(t['tracking_error_mm'] for t in tr)
        obs10[ep['target_speed']].extend(t['tracking_error_mm'] for t in tr[int(len(tr)*0.10):])
    bxB = np.array(sorted(obs0))
    byB0 = np.array([np.percentile(obs0[s],2) for s in bxB])
    byB10 = np.array([np.percentile(obs10[s],2) for s in bxB])

    fig, axes = plt.subplots(1, 2, figsize=(26, 10.5))
    ax = axes[0]
    ax.scatter(bx, by0, s=200, marker='s', c=COL_BOUNDARY, edgecolors='black',
               zorder=6, label='Transient-inclusive 2%ile (as recorded)')
    ax.plot(xg, fsat(xg,*p_sat), color=COL_BOUNDARY, lw=3.2,
            label=f'Saturation: $E_{{max}}$ = {p_sat[0]:.2f} mm')
    ax.scatter(bx, by10, s=200, marker='o', c=COL_LINEAR, edgecolors='black',
               zorder=6, label='Steady-state 2%ile (10% trim)')
    ax.plot(xg, flag(xg,*p_lag), color=COL_LINEAR, lw=3.2,
            label=f'Lag law: $e = t_{{lag}}v$, $t_{{lag}}$ = {p_lag[0]:.0f} ms')
    ax.scatter(bxB, byB0, s=240, marker='s', facecolors='none',
               edgecolors=COL_BOUNDARY, lw=2.6, zorder=6,
               label='Prospective (0.35, 0.40 m/s)')
    ax.scatter(bxB, byB10, s=240, marker='o', facecolors='none',
               edgecolors=COL_LINEAR, lw=2.6, zorder=6)
    ax.axvspan(0.30, 0.42, alpha=0.07, color='gray')
    ax.set_xlabel('Commanded speed (m/s)', fontsize=F_AXLABEL)
    ax.set_ylabel('Boundary error (mm)', fontsize=F_AXLABEL)
    ax.tick_params(labelsize=F_TICK)
    ax.set_xlim(0, 0.43); ax.set_ylim(0, 26)
    ax.set_title('(a)', loc='left', fontweight='bold', fontsize=F_PANEL)
    handles_a, labels_a = ax.get_legend_handles_labels()
    ax = axes[1]
    for trim, col in [(0.0, COL_BOUNDARY), (0.05, COL_AMBER),
                      (0.10, COL_LINEAR), (0.20, '#5b3a8f')]:
        _, byt = _robot_boundary(trim)
        ax.plot(bx, byt, '-o', ms=9, lw=2.6, color=col, label=f'trim {trim:.0%}')
    ax.set_xlabel('Commanded speed (m/s)', fontsize=F_AXLABEL)
    ax.set_ylabel('2nd-percentile error (mm)', fontsize=F_AXLABEL)
    ax.tick_params(labelsize=F_TICK)
    ax.legend(loc='upper left', fontsize=F_LEGEND)
    ax.set_title('(b)', loc='left', fontweight='bold', fontsize=F_PANEL)
    plt.tight_layout()
    fig.legend(handles_a, labels_a, loc='upper center',
               bbox_to_anchor=(0.5, -0.03), ncol=2,
               fontsize=F_LEGEND, framealpha=0.95, frameon=True)
    plt.savefig(OUT/'fig5_two_regime.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT/'fig5_two_regime.png', bbox_inches='tight', facecolor='white', dpi=300)
    plt.close(); print('Saved fig5_two_regime')

def make_figure8_uncertainty():
    bt = cache_bootstraps()
    fig, axes = plt.subplots(1, 3, figsize=(32, 10))
    ax = axes[0]
    ax.hist(bt['emax'], bins=40, color=COL_BOUNDARY, alpha=0.75)
    lo, hi = np.percentile(bt['emax'], [2.5, 97.5])
    ax.axvline(7.74, color='black', lw=3, label='point estimate 7.74')
    ax.axvspan(lo, hi, color=COL_BOUNDARY, alpha=0.18,
               label=f'95% CI [{lo:.2f}, {hi:.2f}]')
    sel = dict(zip(list(bt['sel_names']), list(bt['sel_counts']))); N = int(bt['N'])
    ax.text(0.97, 0.95, f"saturation selected\n{sel.get('saturation',0)/N:.0%} of replicates\n(stratified: 100%)",
            transform=ax.transAxes, ha='right', va='top', fontsize=F_ANNOT,
            bbox=dict(boxstyle='round', fc='white', ec='gray', alpha=0.9))
    ax.set_xlabel('$E_{max}$ (mm), episode bootstrap', fontsize=F_AXLABEL)
    ax.set_ylabel('Replicates', fontsize=F_AXLABEL); ax.tick_params(labelsize=F_TICK)
    handles_a, labels_a = ax.get_legend_handles_labels()
    ax.set_title('(a)', loc='left', fontweight='bold', fontsize=F_PANEL)
    ax = axes[1]
    ax.hist(bt['al_push'], bins=40, color='#8f1f1f', alpha=0.75, label='push-level')
    ax.hist(bt['al_shape'], bins=40, color=COL_AMBER, alpha=0.45, label='shape-cluster')
    ax.axvline(2.0, color='black', lw=3, ls='--', label=r'$\alpha=2$ (kinetic energy)')
    ax.set_xlabel(r'$\alpha$, bootstrap ($\tau=0.02$)', fontsize=F_AXLABEL)
    ax.set_ylabel('Replicates', fontsize=F_AXLABEL); ax.tick_params(labelsize=F_TICK)
    handles_b, labels_b = ax.get_legend_handles_labels()
    ax.set_title('(b)', loc='left', fontweight='bold', fontsize=F_PANEL)
    ax = axes[2]
    taus = [0.005, 0.01, 0.02, 0.05]
    means = [bt[f'al_tau_{t}'].mean() for t in taus]
    los = [np.percentile(bt[f'al_tau_{t}'], 2.5) for t in taus]
    his = [np.percentile(bt[f'al_tau_{t}'], 97.5) for t in taus]
    ax.errorbar(taus, means,
                yerr=[np.array(means)-np.array(los), np.array(his)-np.array(means)],
                fmt='o-', color='#8f1f1f', capsize=6, lw=2.8, ms=11)
    ax.axhline(2.0, color='black', ls='--', lw=2.4)
    ax.set_xscale('log'); ax.set_xticks(taus); ax.set_xticklabels([str(t) for t in taus])
    ax.set_xlabel(r'Quantile level $\tau$', fontsize=F_AXLABEL)
    ax.set_ylabel(r'Fitted exponent $\alpha$', fontsize=F_AXLABEL)
    ax.tick_params(labelsize=F_TICK)
    ax.set_title('(c)', loc='left', fontweight='bold', fontsize=F_PANEL)
    plt.tight_layout()
    fig.legend(handles_a + handles_b, labels_a + labels_b,
               loc='upper center', bbox_to_anchor=(0.5, -0.03), ncol=3,
               fontsize=F_LEGEND, framealpha=0.95, frameon=True)
    plt.savefig(OUT/'fig6_uncertainty.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT/'fig6_uncertainty.png', bbox_inches='tight', facecolor='white', dpi=300)
    plt.close(); print('Saved fig6_uncertainty')

def make_figure9_synth():
    sg = cache_synth()
    fig, axes = plt.subplots(1, 2, figsize=(24, 9.5), constrained_layout=True)
    for k, (ax, key, title) in enumerate([
            (axes[0], 'easy', '(a)'), (axes[1], 'hard', '(b)')]):
        g = sg[key]
        im = ax.imshow(g, origin='lower', vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
        ax.set_xticks(range(len(sg['B_grid']))); ax.set_xticklabels(sg['B_grid'], fontsize=F_TICK)
        ax.set_yticks(range(len(sg['NB_grid'])))
        ax.set_yticklabels(sg['NB_grid'] if k == 0 else [], fontsize=F_TICK)
        ax.set_xlabel('Number of bins B', fontsize=F_AXLABEL)
        if k == 0: ax.set_ylabel('Per-bin sample size $n_b$', fontsize=F_AXLABEL)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=F_PANEL)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, f'{g[i,j]:.2f}', ha='center', va='center', fontsize=F_ANNOT)
    cb = fig.colorbar(im, ax=axes, shrink=0.78)
    cb.set_label('Selection accuracy', fontsize=F_AXLABEL)
    cb.ax.tick_params(labelsize=F_TICK)
    plt.savefig(OUT/'fig7_synthetic.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT/'fig7_synthetic.png', bbox_inches='tight', facecolor='white', dpi=300)
    plt.close(); print('Saved fig7_synthetic')

def make_figure10_prospective():
    A = _prospective('A'); B = _prospective('B')
    obsB = _p2_by(B)
    pred = {'square':  lambda s: 7.646*(1-np.exp(-14.683*s)),
            'circle':  lambda s: 5.566*(1-np.exp(-17.236*s))+0.819,
            'figure8': lambda s: 11.805*(1-np.exp(-8.198*s))}
    fig, axes = plt.subplots(1, 2, figsize=(26, 10.5))
    ax = axes[0]
    mk = {'square':'s','circle':'o','figure8':'^'}
    cl = {'square':COL_BOUNDARY,'circle':COL_ACCENT,'figure8':COL_LINEAR}
    for ty in pred:
        for sp in (0.35, 0.40):
            ax.scatter(pred[ty](sp), obsB[(ty,sp)], marker=mk[ty], s=240,
                       c=cl[ty], edgecolors='black', zorder=5,
                       label=ty if sp == 0.35 else None)
    lims = [6, 13.5]
    ax.plot(lims, lims, 'k--', lw=2, alpha=0.6)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel('Predicted 2%ile error (mm)\n(frozen before collection)', fontsize=F_AXLABEL)
    ax.set_ylabel('Observed 2%ile (mm)', fontsize=F_AXLABEL)
    ax.tick_params(labelsize=F_TICK)
    handles_a, labels_a = ax.get_legend_handles_labels()
    ax.set_title('(a)', loc='left', fontweight='bold', fontsize=F_PANEL)
    ax = axes[1]
    fsat = lambda s,e,k,b: e*(1-np.exp(-k*s))+b
    xg = np.linspace(0.03, 0.42, 200)
    allp = _p2_by(A)
    allp.update({k: v for k, v in obsB.items() if k[0] in ('star','spiral','random')})
    ncl = {'star':'#5b3a8f','spiral':COL_AMBER,'random':'#4a4a4a'}
    for ty in ('star','spiral','random'):
        sps = sorted(set(s for (t, s) in allp if t == ty))
        ys = [allp[(ty, s)] for s in sps]
        ax.scatter(sps, ys, marker='D', s=170, c=ncl[ty], edgecolors='black',
                   zorder=5, label=ty)
        if ty != 'random':
            popt,_ = curve_fit(fsat, sps, ys, p0=[7,15,0],
                               bounds=([0,0,0],[50,200,50]), maxfev=8000)
            ax.plot(xg, fsat(xg,*popt), color=ncl[ty], lw=2.8,
                    label=f'  saturation, $E_{{max}}$ = {popt[0]+popt[2]:.1f} mm')
        else:
            ax.plot(sps, ys, color=ncl[ty], lw=2, ls=':',
                    label='  no reliable family ($\\Delta$BIC = 0.3)')
    ax.set_xlabel('Commanded speed (m/s)', fontsize=F_AXLABEL)
    ax.set_ylabel('2%ile error (mm)', fontsize=F_AXLABEL)
    ax.tick_params(labelsize=F_TICK)
    handles_b, labels_b = ax.get_legend_handles_labels()
    ax.set_title('(b)', loc='left', fontweight='bold', fontsize=F_PANEL)
    plt.tight_layout()
    fig.legend(handles_a + handles_b, labels_a + labels_b,
               loc='upper center', bbox_to_anchor=(0.5, -0.03), ncol=3,
               fontsize=F_LEGEND, framealpha=0.95, frameon=True)
    plt.savefig(OUT/'fig8_prospective.pdf', bbox_inches='tight', facecolor='white')
    plt.savefig(OUT/'fig8_prospective.png', bbox_inches='tight', facecolor='white', dpi=300)
    plt.close(); print('Saved fig8_prospective')


if __name__ == '__main__':
    # Figures 1-4 are generated at import by the original module-level
    # code above; call the wrapper only if the guard-rename applied.
    if '_run_original_figures' in globals():
        _run_original_figures()
    # Manuscript figures 1-4 (patched originals) run from the original main()
    # above; the four revision figures run here.
    make_figure7_two_regime()
    make_figure8_uncertainty()
    make_figure9_synth()
    make_figure10_prospective()
