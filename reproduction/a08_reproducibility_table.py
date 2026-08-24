"""December-vs-August reproducibility: single-episode p2 per condition."""
from common import *
import glob
data=json.load(open(ROBOT_FILE))
dec=defaultdict(list)
for ep in data['episodes']:
    errs=np.array([t['tracking_error_mm'] for t in ep['transitions']
                   if t['speed_m_s']>=0.005])
    dec[(ep['trajectory_type'],ep['target_speed'])].append(np.percentile(errs,2))
f=sorted((glob.glob('ii_mbrl_prospective_repl_*.json') or glob.glob('data/ii_mbrl_prospective_repl_*.json') or glob.glob('../data/ii_mbrl_prospective_repl_*.json')))[-1]
new={}
for ep in json.load(open(f))['episodes']:
    errs=np.array([t['tracking_error_mm'] for t in ep['transitions']
                   if t['speed_m_s']>=0.005])
    new[(ep['trajectory_type'],ep['target_speed'])]=np.percentile(errs,2)
devs=[]
for (ty,sp),v in sorted(new.items()):
    reps=dec[(ty,sp)]; m=np.mean(reps); devs.append(v-m)
    print(f'{ty} @ {sp}: Dec mean {m:.2f} [{min(reps):.2f},{max(reps):.2f}] '
          f'Aug {v:.2f} dev {v-m:+.3f}')
print(f'mean |dev| = {np.mean(np.abs(devs)):.3f} mm, max = {np.max(np.abs(devs)):.3f} mm')
