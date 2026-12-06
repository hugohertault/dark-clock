import sys; sys.path.insert(0,'/mnt/project-files/continuum-lambda/mimetique/higgs')
import fphi_r as M, numpy as np, json
from scipy.optimize import minimize
out={}
for kind,free in (('L',False),('B',True)):
    rows=[]
    for h in np.arange(0.670,0.7251,0.005):
        best=1e10
        for x0 in ([0.12,0.02237,0.0],[0.122,0.0224,0.02],[0.125,0.0225,0.035]):
            f=(lambda q: M.chi2([h,q[0],q[1],q[2]],'B',400,False)) if free else (lambda q: M.chi2([h,q[0],q[1],0.0],'B',400,False))
            r=minimize(f,x0 if free else x0[:2],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-4,maxiter=5000))
            best=min(best,r.fun)
        rows.append((float(100*h),float(best))); print(kind,round(100*h,2),round(best,2),flush=True)
    out[kind]=rows
json.dump(out,open('/tmp/prof.json','w'))
