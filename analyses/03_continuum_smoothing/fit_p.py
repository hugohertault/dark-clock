from darkboson.paths import res as rpath
import numpy as np, json, time
from darkboson import likelihood as like
from darkboson.sorkin import H_powerV
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,4000); ob=0.02236
def chi(omc,K,p):
    H,V=H_powerV(lna,omc,K,p)
    o=like.observables(lna,H,ob,omc+ob)
    return o, V
# calibrate: LCDM-like K for given p: Lambda0 = 3*h^2(1-Om)/C^2 with h=.683
t=time.time(); o,V=chi(0.1197,1e-7,0.0); print('t',time.time()-t, 'V0',V[-1,0])
V0=V[-1,0]; L0=3*(0.683**2-0.1197-ob)/like.C**2
def tot(x,p):
    omc,lk=x; K=np.exp(lk)*V0**p*L0
    if not (0.09<omc<0.15): return 1e10
    o,V=chi(omc,K,p); 
    c=o['cmb'][0]+o['bao'][0]+o['sn'][0]
    return c if np.isfinite(c) else 1e10
res={}
for p in [0,0.02,0.05,0.1,0.2,0.3,0.5]:
    r=minimize(tot,[0.1197,0.0],args=(p,),method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-3))
    omc,lk=r.x; K=np.exp(lk)*V0**p*L0; o,V=chi(omc,K,p); H=None
    Hh,_=H_powerV(lna,omc,K,p); h=Hh[-1,0]*like.C; a=np.exp(lna)
    rho=((omc+ob)*a**-3+like.OMR*a**-4)/like.C**2; OL=1-rho/Hh[:,0]**2
    zz={z:float(OL[np.argmin(abs(lna+np.log1p(z)))]) for z in [0,1,3,10,1100,1e5]}
    res[p]=dict(chi2=r.fun,omc=omc,K=K,h=h,alpha_eff=K*V[-1,0]**(p-0.5) if p>0 else None,
       Lam0_sqrtV0=float((Hh[-1,0]**2-rho[-1])*3*np.sqrt(V[-1,0])),OmL=zz,parts={k:float(o[k][0]) for k in ['cmb','bao','sn']})
    print(p,round(r.fun,2),res[p]['parts'],'h',round(h,4),'OmL',{k:round(v,4) for k,v in zz.items()},'Λ0√V0',res[p]['Lam0_sqrtV0'],flush=True)
json.dump(res,open(rpath('fit_p.json'),'w'),indent=1,default=float)
