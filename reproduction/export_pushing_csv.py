import numpy as np, h5py, csv
from pathlib import Path

def parse_speed(name):
    if 'v=' not in name: return None
    try: return float(name.split('v=')[1].split('_')[0])
    except Exception: return None

rows = []
for p in Path('pushing_data').rglob('*.h5'):
    sp = parse_speed(p.name)
    if sp is None or sp <= 0: continue
    try:
        with h5py.File(p, 'r') as f:
            if 'ft_wrench' not in f: continue
            ft = np.array(f['ft_wrench'])
            if ft.ndim != 2 or ft.shape[0] < 10 or ft.shape[1] < 3: continue
            mag = np.sqrt(ft[:, 1]**2 + ft[:, 2]**2)
            v = float(np.var(mag))
            if not np.isfinite(v) or v <= 0: continue
    except Exception:
        continue
    rows.append((p.name, sp, v, len(mag)))

with open('pushing_per_push.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['filename', 'speed_mm_s', 'force_variance_N2', 'n_samples'])
    w.writerows(rows)
print(f"Wrote pushing_per_push.csv with {len(rows)} rows")
