"""Two-regime analysis: boundary under per-episode transient trimming, the
steady-state lag law, and its prospective check on Phase B."""
from common import *
import glob
for trim in (0.0,0.05,0.10,0.20):
    bx,by,_ = robot_boundary(trim)
    name,b0,popt,fn = select(bx,by,FAM_R)
    print(f'trim={trim:.0%}: winner={name} R2={r2s(by,fn(bx,*popt)):.4f} '
          f'points={[f"{v:.2f}" for v in by]}')
bx,by,_ = robot_boundary(0.10)
flag=lambda s,t: t*s
p,_=curve_fit(flag,bx,by,p0=[60]); print(f'lag law t_lag={p[0]:.1f} ms, '
    f'R2={r2s(by,flag(bx,*p)):.4f}')
fB=sorted((glob.glob('ii_mbrl_prospective_B_*.json') or glob.glob('data/ii_mbrl_prospective_B_*.json') or glob.glob('../data/ii_mbrl_prospective_B_*.json')))
if fB:
    B=json.load(open(fB[-1])); eb=defaultdict(list)
    for ep in B['episodes']:
        if ep['trajectory_type'] not in ('square','circle','figure8'): continue
        tr=[t for t in ep['transitions'] if t['speed_m_s']>=0.005]
        eb[ep['target_speed']].extend(t['tracking_error_mm'] for t in tr[int(len(tr)*0.10):])
    for sp in sorted(eb):
        print(f'  Phase B trimmed p2 @ {sp}: {np.percentile(eb[sp],2):.2f} '
              f'(lag law: {flag(sp,*p):.2f})')
