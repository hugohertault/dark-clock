from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.sorkin import H_powerV
from scipy.optimize import minimize
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fit_p.py')).read().split('res={}')[0].split("t=time.time()")[0])
o,V=chi(0.1197,1e-7,0.0); V0=V[-1,0]; L0=3*(0.683**2-0.1197-ob)/like.C**2
# p free
def tot3(x):
    omc,lk,p=x; K=np.exp(lk)*V0**p*L0
    if not (0.09<omc<0.15): return 1e10
    o,V=chi(omc,K,p); c=o['cmb'][0]+o['bao'][0]+o['sn'][0]; return c if np.isfinite(c) else 1e10
r=minimize(tot3,[0.1197,0.0,0.0],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=3000))
print('p libre',r.x,r.fun)
# profile p
prof={}
for p in [-0.03,-0.02,-0.01,-0.005,0,0.005,0.01,0.02]:
    rr=minimize(lambda x:tot3([x[0],x[1],p]),[r.x[0],r.x[1]],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4))
    prof[p]=rr.fun; print(p,round(rr.fun,2),flush=True)
# p=1/2 mean field: scan alpha=K directly, omc grid
best=(1e99,None)
for omc in [0.11,0.12,0.13]:
  for al in np.geomspace(1e-3,3,40):
    H,V=H_powerV(lna,omc,al,0.5); o=like.observables(lna,H,ob,omc+ob)
    c=o['cmb'][0]+o['bao'][0]+o['sn'][0]
    a=np.exp(lna); rho=((omc+ob)*a**-3+like.OMR*a**-4)/like.C**2; OL=1-rho/H[:,0]**2
    if c<best[0]: best=(c,dict(omc=omc,alpha=al,h=H[-1,0]*like.C,OL0=OL[-1],OLrec=OL[np.argmin(abs(lna+np.log(1101)))],OLbbn=OL[np.argmin(abs(lna+np.log(1e9)))],parts={k:float(o[k][0]) for k in ['cmb','bao','sn']}))
print('p=1/2 best',best)
# what alpha gives OmL0=0.7 at p=1/2, and OmL at recombination then
for al in [0.01,0.03,0.1,0.3,0.74,1]:
    H,V=H_powerV(lna,0.12,al,0.5); a=np.exp(lna); rho=((0.12+ob)*a**-3+like.OMR*a**-4)/like.C**2; OL=1-rho/H[:,0]**2
    print('alpha',al,'h',round(H[-1,0]*like.C,3),'OmL z=0,1,1100,1e9:',[round(OL[np.argmin(abs(lna+np.log1p(z)))],3) for z in [0,1,1100,1e9]])
json.dump(dict(pfree=dict(x=list(r.x),chi2=r.fun),profile=prof,half=best),open(rpath('fit_p2.json'),'w'),indent=1,default=float)
