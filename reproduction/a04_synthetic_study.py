"""Synthetic ground-truth study (Reviewer 3, point 2): selection accuracy
over (B, n_b) for all five truths plus a misspecified truth."""
from common import *
rng = np.random.default_rng(31)
TR = {'saturation': lambda x: f_sat(x,7.74,13.27,0.0),
 'power': lambda x: f_power(x,40.0,2.0,1.0),
 'linear': lambda x: f_linear(x,17.8,3.1),
 'log': lambda x: f_log(x,21.0,2.9),
 'sqrt': lambda x: f_sqrt(x,14.0,0.65),
 'misspec_satlin': lambda x: f_sat(x,6.0,13.0,0.0)+8.0*x}
for tn,ft in TR.items():
    for n_b in (150,2000):
        for B in (8,16):
            xs=np.linspace(0.03,0.30,B); sel=defaultdict(int)
            for r in range(50):
                by=np.array([np.percentile(ft(x)+rng.exponential(3.0,n_b),2) for x in xs])
                sel[select(xs,by,FAM_R,maxfev=2000)[0]]+=1
            acc=sel.get(tn,0)/50
            print(f'{tn:<16} n_b={n_b:<5} B={B:<3} acc={acc:.2f} sel={dict(sel)}')
