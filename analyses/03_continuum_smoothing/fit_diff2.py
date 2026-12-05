from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fit_diff.py')).read().split('r=minimize')[0])
from scipy.optimize import minimize
prof={}
for xi in [-0.05,0.03,0.05,0.08,0.12,0.16]:
    rr=minimize(lambda x:tot([x[0],x[1],xi]),[0.687,0.1203],method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4))
    prof[xi]=rr.fun; print(xi,round(rr.fun,2),rr.x,flush=True)
# effective w(z) of the total dark energy for xi=0.031 (DM loss counted as DE, standard convention a^-3 for DM)
h,omc,xi=0.68798599,0.12036391,0.03107009
H,Ls=H_diffusion(lna,h,omc,xi); a=np.exp(lna); C=like.C
rde=H**2-((omc+ob)*a**-3+like.OMR*a**-4)/C**2
w=-1-np.gradient(np.log(np.abs(rde)),lna)/3
for z in [0,0.3,0.5,1,2]: i=np.argmin(abs(lna+np.log1p(z))); print('z',z,'w_eff',round(w[i],4))
json.dump(prof,open(rpath('fit_diff2.json'),'w'),default=float)
