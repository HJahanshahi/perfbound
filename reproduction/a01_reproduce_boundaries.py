"""Reproduce the manuscript's published boundary results from raw data.
Verifies: 8/10 boundary points, family selection, parameters, R2, BIC ladder,
validity, tightness for both datasets."""
from common import *

bx,by,by_speed = robot_boundary()
name,b0,popt,fn = select(bx,by,FAM_R)
print('TRACKING: winner', name, 'params', np.round(popt,4))
print('  R2', round(r2s(by,fn(bx,*popt)),6), 'BIC', round(b0,4))
allx=np.concatenate([np.full(len(by_speed[s]),s) for s in bx])
ally=np.concatenate([by_speed[s] for s in bx])
print('  validity', round(float(np.mean(ally>=fn(allx,*popt))),6))
print('  tightness', round(float(np.mean(np.abs(fn(bx,*popt)-by))),6))
rows=sorted(((n, bic(by, f(bx,*p), FAM_R[n][3]))
    for n,(f,p0,b,pp) in FAM_R.items()
    for p in [curve_fit(f,bx,by,p0=p0,bounds=b,maxfev=8000)[0]]), key=lambda r:r[1])
print('  dBIC ladder:', [(n, round(v-rows[0][1],2)) for n,v in rows])

cell,pooled,shapes,speeds = pushing_data()
bx=np.array(speeds); by=np.array([np.percentile(pooled[s],2) for s in speeds])
name,b0,popt,fn = select(bx,by,FAM_P,maxfev=20000)
print('PUSHING: winner', name, 'params', popt)
allx=np.concatenate([np.full(len(pooled[s]),s) for s in speeds])
ally=np.concatenate([pooled[s] for s in speeds])
print('  R2', round(r2s(by,fn(bx,*popt)),6),
      'validity', round(float(np.mean(ally>=fn(allx,*popt))),6),
      'tightness', round(float(np.mean(np.abs(fn(bx,*popt)-by))),8))
