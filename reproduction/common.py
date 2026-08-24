import json, numpy as np
from scipy.optimize import curve_fit
from collections import defaultdict


import os as _os
def find_data(name):
    """Locate a data file: cwd, ./data, ../data."""
    for d in ('.', 'data', _os.path.join('..', 'data')):
        p = _os.path.join(d, name)
        if _os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name}: place it in the repo data/ folder")

ROBOT_FILE = find_data('ii_mbrl_extended_20251223_131638.json')
PUSHING_CSV = find_data('pushing_per_push.csv')
TAU = 0.02

def f_linear(s,k,b): return k*s+b
def f_power(s,k,alpha,a): return a + k*np.power(np.maximum(s,1e-9),alpha)
def f_sat(s,e,k,b): return e*(1-np.exp(-k*s))+b
def f_log(s,k,b): return k*np.log(s+1)+b
def f_sqrt(s,k,b): return k*np.sqrt(np.maximum(s,0))+b
FAM_R = {'linear':(f_linear,[10,0],([0,0],[200,50]),2),
 'power':(f_power,[10,1,0],([0,0.1,0],[200,5,50]),3),
 'saturation':(f_sat,[7,15,0],([0,0,0],[50,200,50]),3),
 'log':(f_log,[10,0],([0,-50],[200,50]),2),
 'sqrt':(f_sqrt,[10,0],([0,0],[200,50]),2)}
FAM_P = {'linear':(f_linear,[1e-3,0],([0,0],[1e2,50]),2),
 'power':(f_power,[1e-5,1.5,0],([0,0.1,0],[1e2,5,50]),3),
 'saturation':(f_sat,[1,0.01,0],([0,0,0],[1e3,10,50]),3),
 'log':(f_log,[0.1,0],([0,-50],[1e2,50]),2),
 'sqrt':(f_sqrt,[1e-2,0],([0,0],[1e2,50]),2)}

def bic(yt,yp,p):
    n=len(yt); rss=max(np.sum((yt-yp)**2),1e-12)
    return n*np.log(rss/n)+p*np.log(n)

def r2s(yt,yp):
    sr=np.sum((yt-yp)**2); st=np.sum((yt-yt.mean())**2)
    return 1-sr/st if st>0 else 0.0

def select(bx,by,fams,maxfev=8000):
    best=(None,np.inf,None,None)
    for name,(fn,p0,bounds,p) in fams.items():
        try:
            popt,_=curve_fit(fn,bx,by,p0=p0,bounds=bounds,maxfev=maxfev)
            v=bic(by,fn(bx,*popt),p)
            if v<best[1]: best=(name,v,popt,fn)
        except Exception: pass
    return best

def robot_transitions(trim=0.0):
    data=json.load(open(ROBOT_FILE))
    by_speed=defaultdict(list); episodes=defaultdict(list); cells=defaultdict(list)
    for ep in data['episodes']:
        tr=[t for t in ep['transitions'] if t['speed_m_s']>=0.005]
        errs=np.array([t['tracking_error_mm'] for t in tr[int(len(tr)*trim):]])
        by_speed[ep['target_speed']].extend(errs)
        episodes[ep['target_speed']].append(errs)
        cells[(ep['target_speed'],ep['trajectory_type'])].append(errs)
    return by_speed, episodes, cells

def robot_boundary(trim=0.0):
    by_speed,_,_ = robot_transitions(trim)
    bx=np.array(sorted(by_speed))
    by=np.array([np.percentile(by_speed[s],TAU*100) for s in bx])
    return bx,by,by_speed

def pushing_data():
    import csv, re
    rows=[]
    with open(PUSHING_CSV) as f:
        for r in csv.DictReader(f):
            m=re.match(r'motion_surface=\w+_shape=(\w+)_a=', r['filename'])
            rows.append((m.group(1) if m else '?', float(r['speed_mm_s']),
                         float(r['force_variance_N2'])))
    fv=np.array([r[2] for r in rows]); thr=np.percentile(fv,99)
    rows=[r for r in rows if r[2]<thr]
    cell=defaultdict(list)
    for sh,sp,v in rows: cell[(sh,sp)].append(v)
    cell={k:np.array(v) for k,v in cell.items()}
    speeds=sorted(set(k[1] for k in cell)); shapes=sorted(set(k[0] for k in cell))
    pooled={sp:np.concatenate([cell[(sh,sp)] for sh in shapes]) for sp in speeds}
    return cell, pooled, shapes, speeds
