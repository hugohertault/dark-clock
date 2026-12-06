"""Bosse V>0 (Δω<0 : moins de poussière tôt) : effet sur δ_m (S8) et H0 (priors compressés), à paramètres tardifs ΛCDM."""
import sys; sys.path.insert(0,'/tmp/ev')
import numpy as np, json
from growth_well import run
from mimwell import chi
from scipy.optimize import minimize
ref=run(0.6832,0.11972,0,5000,0.3); out={}
for zc in [2000,5000,20000]:
    for dw in [-0.002,-0.005,-0.010]:
        r=minimize(lambda p:chi(list(p),False,zc,0.3,fix_dw=None) if False else chi([p[0],p[1],0],False,zc,0.3),[0.683,0.12],method='Nelder-Mead')
        # bump: allow negative dw -> evaluate chi with modified bounds
        import mimwell
        def c2(p):
            h,omc=p
            if not(0.5<h<0.9 and 0.08<omc<0.16): return 1e10
            H=mimwell.H_of(h,omc,dw,zc,0.3); xc=-np.log1p(zc)
            o=mimwell.L.observables(mimwell.lna,H[:,None],mimwell.ob,omc+mimwell.ob,om_early=omc+mimwell.ob+dw*mimwell.S(-np.log1p(1090.),xc,0.3))
            return float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
        b=minimize(c2,[0.683,0.12],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-6))
        h,omc=b.x; d=run(h,omc,dw,zc,0.3)/ref
        out[f'{zc}_{dw}']=dict(H0=100*h,omc=omc,chi2=b.fun,delta_ratio=d)
        print('z_c=%6d Δω=%+.3f  H0=%.2f ωc_tard=%.4f χ²=%.2f (ΛCDM 1422.03)  δ_m/δ_ΛCDM=%.3f'%(zc,dw,100*h,omc,b.fun,d))
json.dump(out,open('/tmp/ev/s8_bump.json','w'),indent=1)
