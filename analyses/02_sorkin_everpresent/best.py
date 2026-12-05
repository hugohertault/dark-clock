from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.sorkin import sim_sorkin
from darkclock.constants import C, OMR
ob=0.02236; N=6000
xi=np.random.default_rng(1000+48).standard_normal((N,2000))
omc=0.122
lna,H,ok=sim_sorkin(0.3,omc,ob,nseed=2000,N=N,xi=xi,zon=10.)
s=143; Hs=H[:,[s]]
o=like.observables(lna,Hs,ob,omc+ob)
print({k:float(np.ravel(v)[0]) for k,v in o.items()})
a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
rL=(Hs[:,0]**2-rho)  # Lambda/3
H0=Hs[-1,0]
for z in [0,0.3,0.5,0.7,1,1.5,2.3,5]:
    i=np.argmin(abs(lna+np.log1p(z))); print("z=%.1f  rhoL/rhoc0=%.3f  OmL(z)=%.3f"%(z,rL[i]/H0**2,rL[i]/Hs[i,0]**2))
# ref
ref=json.load(open(rpath('ref.json'))); print({k:(ref[k]['chi2'],ref[k]['parts']) for k in ref})
# distribution of h and OmL0 among ok seeds at alpha 0.3 zon10 for this chunk
h=H[-1]*C; OmL0=1-(omc+ob+OMR)/h**2
print("frac ok",ok.mean(),"frac 0.66<h<0.70 & ok",np.mean(ok&(h>0.66)&(h<0.70)))
