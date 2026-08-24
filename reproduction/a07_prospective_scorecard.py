"""Score Phase A/B data against preregistered_predictions.json (P1-P5)."""
from common import *
import glob
sat_pooled=lambda s: 7.743094252887597*(1-np.exp(-13.266407101690834*s))
pred_type={'square': lambda s: 7.646*(1-np.exp(-14.683*s)),
 'circle': lambda s: 5.566*(1-np.exp(-17.236*s))+0.819,
 'figure8': lambda s: 11.805*(1-np.exp(-8.198*s))}
def load(ph):
    f=sorted((glob.glob(f'ii_mbrl_prospective_{ph}_*.json') or glob.glob(f'data/ii_mbrl_prospective_{ph}_*.json') or glob.glob(f'../data/ii_mbrl_prospective_{ph}_*.json')))[-1]
    d=json.load(open(f)); rows=[]
    for ep in d['episodes']:
        errs=np.array([t['tracking_error_mm'] for t in ep['transitions']
                       if t['speed_m_s']>=0.005])
        rows.append((ep['trajectory_type'],ep['target_speed'],errs))
    return rows
A,B=load('A'),load('B')
above=tot=0
for ty,sp,e in A+B:
    above+=np.sum(e>=sat_pooled(sp)); tot+=len(e)
print(f'P1 validity: {above/tot:.3f} (pass if >=0.95)')
for sp in (0.35,0.40):
    pooled=np.concatenate([e for ty,s,e in B if s==sp and ty in pred_type])
    p2=np.percentile(pooled,2)
    print(f'P2 pooled p2 @ {sp}: {p2:.2f} (band [6.5,9.0])')
for ty in pred_type:
    for sp in (0.35,0.40):
        obs=np.percentile(np.concatenate([e for t,s,e in B if t==ty and s==sp]),2)
        print(f'P3 {ty} @ {sp}: obs={obs:.2f} pred={pred_type[ty](sp):.2f}')
for ty in ('star','spiral','random'):
    d=defaultdict(list)
    for t,s,e in A+B:
        if t==ty: d[s].append(e)
    bx=np.array(sorted(d)); by=np.array([np.percentile(np.concatenate(d[s]),2) for s in bx])
    name,b0,popt,fn=select(bx,by,FAM_R)
    rows=sorted(((n,bic(by,f(bx,*curve_fit(f,bx,by,p0=p0,bounds=bb,maxfev=8000)[0]),FAM_R[n][3]))
                 for n,(f,p0,bb,pp) in FAM_R.items()),key=lambda r:r[1])
    print(f'P4/P5 {ty}: winner={name} dBIC2nd=+{rows[1][1]-rows[0][1]:.2f} '
          f'points={[f"{v:.2f}" for v in by]}')
