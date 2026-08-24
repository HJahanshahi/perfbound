"""Cluster bootstraps (Reviewer 3, points 3-4).
Tracking: episode-exchangeable (uncertainty incl. task composition) and
design-stratified (repetition-only). Pushing: push-level and shape-cluster.
Reports family-selection frequencies and parameter CIs (E_max, k, alpha)."""
from common import *
rng = np.random.default_rng(42)
N_EX, N_ST, N_PUSH, N_SHAPE = 1500, 600, 700, 500

_,episodes,cells = robot_transitions()
targets=sorted(episodes); types=sorted(set(k[1] for k in cells))
sel=defaultdict(int); emax=[]; kk=[]
for b in range(N_EX):
    bx,by=[],[]
    for tgt in targets:
        eps=episodes[tgt]; idx=rng.integers(0,len(eps),len(eps))
        bx.append(tgt); by.append(np.percentile(np.concatenate([eps[i] for i in idx]),2))
    name,_,popt,_=select(np.array(bx),np.array(by),FAM_R,maxfev=3000)
    sel[name]+=1
    if name=='saturation': emax.append(popt[0]+popt[2]); kk.append(popt[1])
print('tracking exchangeable:', {k:f'{v/N_EX:.1%}' for k,v in sel.items()})
print(f'  E_max CI [{np.percentile(emax,2.5):.2f},{np.percentile(emax,97.5):.2f}]',
      f'k CI [{np.percentile(kk,2.5):.2f},{np.percentile(kk,97.5):.2f}]')
sel2=defaultdict(int)
for b in range(N_ST):
    bx,by=[],[]
    for tgt in targets:
        pooled=[]
        for ty in types:
            eps=cells[(tgt,ty)]; idx=rng.integers(0,len(eps),len(eps))
            pooled.extend(eps[i] for i in idx)
        bx.append(tgt); by.append(np.percentile(np.concatenate(pooled),2))
    sel2[select(np.array(bx),np.array(by),FAM_R,maxfev=3000)[0]]+=1
print('tracking stratified:', {k:f'{v/N_ST:.1%}' for k,v in sel2.items()})

cell,pooled,shapes,speeds = pushing_data()
bx=np.array(speeds)
def alph(by):
    p,_=curve_fit(f_power,bx,np.array(by),p0=[1e-5,1.5,0],
                  bounds=([0,0.1,0],[1e2,5,50]),maxfev=3000)
    return p[1]
al=[]; selp=defaultdict(int)
for b in range(N_PUSH):
    by=[np.percentile(pooled[sp][rng.integers(0,len(pooled[sp]),len(pooled[sp]))],2)
        for sp in speeds]
    name,_,popt,_=select(bx,np.array(by),FAM_P,maxfev=3000)
    selp[name]+=1
    if name=='power': al.append(popt[1])
print('pushing push-level:', {k:f'{v/N_PUSH:.1%}' for k,v in selp.items()},
      f'alpha CI [{np.percentile(al,2.5):.3f},{np.percentile(al,97.5):.3f}]')
al2=[]
for b in range(N_SHAPE):
    ch=[shapes[i] for i in rng.integers(0,len(shapes),len(shapes))]
    by=[np.percentile(np.concatenate([cell[(sh,sp)] for sh in ch]),2) for sp in speeds]
    try: al2.append(alph(by))
    except Exception: pass
print(f'pushing shape-cluster alpha CI [{np.percentile(al2,2.5):.3f},{np.percentile(al2,97.5):.3f}]')
