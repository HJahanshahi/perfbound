"""Tau sensitivity (Reviewer 3, point 8): family stability across tau and
alpha(tau) with push-level bootstrap CIs."""
from common import *
rng = np.random.default_rng(11)
TAUS=[0.005,0.01,0.02,0.05,0.10]

by_speed,_,_ = robot_transitions()
bx=np.array(sorted(by_speed))
print('TRACKING:')
for tau in TAUS:
    by=np.array([np.percentile(by_speed[s],tau*100) for s in bx])
    name,b0,popt,fn=select(bx,by,FAM_R)
    rows=sorted(((n,bic(by,f(bx,*curve_fit(f,bx,by,p0=p0,bounds=b,maxfev=8000)[0]),FAM_R[n][3]))
                 for n,(f,p0,b,pp) in FAM_R.items()),key=lambda r:r[1])
    print(f'  tau={tau}: winner={name} dBIC2nd=+{rows[1][1]-rows[0][1]:.2f} R2={r2s(by,fn(bx,*popt)):.3f}')

cell,pooled,shapes,speeds = pushing_data()
bx=np.array(speeds)
print('PUSHING (with alpha CIs):')
for tau in [0.005,0.01,0.02,0.05]:
    by=np.array([np.percentile(pooled[s],tau*100) for s in speeds])
    popt,_=curve_fit(f_power,bx,by,p0=[1e-5,1.5,0],bounds=([0,0.1,0],[1e2,5,50]),maxfev=8000)
    al=[]
    for b in range(400):
        byb=[np.percentile(pooled[sp][rng.integers(0,len(pooled[sp]),len(pooled[sp]))],tau*100)
             for sp in speeds]
        try:
            p,_=curve_fit(f_power,bx,np.array(byb),p0=[1e-5,1.5,0],
                          bounds=([0,0.1,0],[1e2,5,50]),maxfev=3000)
            al.append(p[1])
        except Exception: pass
    print(f'  tau={tau}: alpha={popt[1]:.3f} CI [{np.percentile(al,2.5):.3f},{np.percentile(al,97.5):.3f}]')
