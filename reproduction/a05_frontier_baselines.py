"""Frontier baselines (Reviewer 3, point 7): FDH, order-alpha, order-m,
DEA-convex, gradient-boosted QR; plus the low-speed-fit extrapolation
benchmark. Requires scikit-learn."""
from common import *
from sklearn.ensemble import GradientBoostingRegressor

def evaluate(label, x_obs, y_obs, bx, by, ours_fn):
    def metr(name,yb,yo):
        print(f'  {name:<16} R2={r2s(by,yb):8.3f} validity={np.mean(y_obs>=yo):.3f} '
              f'tightness={np.mean(np.abs(yb-by)):.4f} '
              f'monotone={bool(np.all(np.diff(yb)>=-1e-9))}')
    print(label)
    metr('Ours', ours_fn(bx), ours_fn(x_obs))
    ux=np.unique(x_obs)
    fdh={x: y_obs[x_obs>=x].min() for x in ux}
    metr('FDH', np.array([fdh[x] for x in bx]), np.array([fdh[x] for x in x_obs]))
    oa={x: np.percentile(y_obs[x_obs>=x],2) for x in ux}
    metr('Order-a', np.array([oa[x] for x in bx]), np.array([oa[x] for x in x_obs]))
    def om_curve(m):
        out={}
        for x in ux:
            y=np.sort(y_obs[x_obs>=x]); n=len(y)
            S=1.0-np.arange(1,n+1)/n
            out[x]=y[0]+np.sum((S[:-1]**m)*np.diff(y))
        return out
    best=(None,9e9)
    for m in (5,10,20,40,80,160,320,640):
        c=om_curve(m); v=np.mean(y_obs>=np.array([c[x] for x in x_obs]))
        if abs(v-0.98)<best[1]: best=(m,abs(v-0.98))
    c=om_curve(best[0])
    metr(f'Order-m(m={best[0]})', np.array([c[x] for x in bx]),
         np.array([c[x] for x in x_obs]))
    g=GradientBoostingRegressor(loss='quantile',alpha=0.02,n_estimators=200,
                                max_depth=2,random_state=0)
    g.fit(x_obs.reshape(-1,1),y_obs)
    metr('GBQR', g.predict(bx.reshape(-1,1)), g.predict(x_obs.reshape(-1,1)))

bx,by,by_speed = robot_boundary()
x_obs=np.concatenate([np.full(len(by_speed[s]),s) for s in bx])
y_obs=np.concatenate([by_speed[s] for s in bx])
name,_,popt,fn = select(bx,by,FAM_R)
evaluate('TRACKING', x_obs, y_obs, bx, by, lambda x: fn(x,*popt))

cell,pooled,shapes,speeds = pushing_data()
bxp=np.array(speeds); byp=np.array([np.percentile(pooled[s],2) for s in speeds])
x_obs=np.concatenate([np.full(len(pooled[s]),s) for s in speeds])
y_obs=np.concatenate([pooled[s] for s in speeds])
name,_,popt,fn = select(bxp,byp,FAM_P,maxfev=20000)
evaluate('PUSHING', x_obs, y_obs, bxp, byp, lambda x: fn(x,*popt))

print('EXTRAPOLATION BENCHMARK (fit low speeds, predict held-out high):')
for label,(bxa,bya,n_tr,fams) in {
        'tracking':(bx,by,6,FAM_R),'pushing':(bxp,byp,7,FAM_P)}.items():
    name,_,popt,fn = select(bxa[:n_tr],bya[:n_tr],fams)
    pred=fn(bxa[n_tr:],*popt)
    print(f'  {label}: ours({name}) predicts {np.round(pred,3)} vs true {np.round(bya[n_tr:],3)}')
