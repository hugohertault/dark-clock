from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as like
from darkboson.sorkin import H_diffusion
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,4000); ob=0.02236
def tot(x):
    h,omc,xi=x
    try: H,Ls=H_diffusion(lna,h,omc,xi)
    except ValueError: return 1e10
    o=like.observables(lna,H[:,None],ob,omc+ob); c=o['cmb'][0]+o['bao'][0]+o['sn'][0]
    return c if np.isfinite(c) else 1e10
r=minimize(tot,[0.683,0.1197,0.001],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=2000))
print('libre',r.x,r.fun,flush=True)
prof={}
for xi in [-0.02,-0.01,-0.005,-0.002,0,0.002,0.005,0.01,0.02]:
    rr=minimize(lambda x:tot([x[0],x[1],xi]),r.x[:2],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4))
    prof[xi]=rr.fun; print(xi,round(rr.fun,2),rr.x,flush=True)
h,omc,xi=r.x; H,Ls=H_diffusion(lna,h,omc,xi); o=like.observables(lna,H[:,None],ob,omc+ob)
json.dump(dict(best=dict(x=list(r.x),chi2=r.fun,parts={k:float(o[k][0]) for k in ['cmb','bao','sn']}),profile=prof),open(rpath('fit_diff.json'),'w'),indent=1,default=float)
