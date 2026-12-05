from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,4000); ob=0.02236; a=np.exp(lna); H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json')))
MPC_GYR=3.26156e-3   # 1 Mpc/c en Gyr
h,omc,w0,wa=ref['w0wa']['x']
# 1) reconstruction : V(a) = -w ρ_DE, puis V(t) via t(a) du modèle w0wa
Hw=like.H_w0wa(lna,h,omc,ob,w0,wa)
w=w0+wa*(1-a); ode=h**2-omc-ob-OMR
rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))/C**2
V=-w*rde; eps=(omc/C**2)*a**-3+(1+w)*rde
t=np.concatenate([[0],np.cumsum(0.5*(1/Hw[1:]+1/Hw[:-1])*(lna[1]-lna[0]))])+1/(2*Hw[0])
dVdt=np.gradient(V,t)
vfun=lambda tt:(np.interp(tt,t,V),np.interp(tt,t,dVdt))
Hm,E,Vv,T=H_mimetic(lna,omc,vfun,ob)
o=like.observables(lna,Hm[:,None],ob,omc+ob); chi=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
print('reconstruction mimétique du w0wa : chi2 =',round(chi,2),'(w0wa :',round(ref['w0wa']['chi2'],2),')')
iz=lambda z:np.argmin(abs(lna+np.log1p(z)))
tab=[]
for z in [3,2,1.5,1,0.7,0.5,0.37,0.2,0]:
    i=iz(z); tab.append(dict(z=z,t_Gyr=float(t[i]*MPC_GYR),V_over_rhocrit0=float(V[i]/(h/C)**2),eps_over_rhoc_std=float(eps[i]/((omc/C**2)*a[i]**-3)),dVdt_sign=int(np.sign(dVdt[i]))))
    print(tab[-1])
imax=np.argmax(V[a>0.1])+np.sum(a<=0.1); print('V max à z=',1/a[imax]-1,'t =',t[imax]*MPC_GYR,'Gyr ; V(max)/V(0) =',V[imax]/V[-1])
# 2) potentiels à bosse (pseudo-Nambu-Goldstone / cosinus, et φ^n e^{-φ/τ})
def fit(vmk,x0s):
    best=None
    for x0 in x0s:
        f=lambda x: (lambda H: 1e10 if not np.all(np.isfinite(H)) else float(sum(like.observables(lna,H[:,None],ob,x[0]+ob)[k][0] for k in ['cmb','bao','sn'])))(H_mimetic(lna,x[0],vmk(x[1:]),ob)[0]) if 0.05<x[0]<0.2 else 1e10
        r=minimize(f,x0,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    return best
cosv=lambda p:(lambda tt:(p[0]*H0R**2*(1+np.cos(tt/(p[1]*T0R)+p[2])), -p[0]*H0R**2*np.sin(tt/(p[1]*T0R)+p[2])/(p[1]*T0R)))
r=fit(cosv,[[0.12,0.4,1.0,0.0],[0.12,0.4,0.5,-1.0],[0.12,0.4,2.0,1.0],[0.12,0.4,0.3,-2.5]])
print('cosinus V0[1+cos(φ/f+θ)] : x',np.round(r.x,4),'chi2',round(r.fun,2),'Δ',round(r.fun-ref['lcdm']['chi2'],2))
bump=lambda p:(lambda tt:(p[0]*H0R**2*np.exp(-0.5*((tt/T0R-p[1])/p[2])**2)+p[3]*H0R**2, -p[0]*H0R**2*np.exp(-0.5*((tt/T0R-p[1])/p[2])**2)*(tt/T0R-p[1])/p[2]**2/T0R))
r2=fit(bump,[[0.12,0.2,0.75,0.2,0.6],[0.12,0.3,0.8,0.3,0.5]])
print('bosse gaussienne + V_inf : x',np.round(r2.x,4),'chi2',round(r2.fun,2),'Δ',round(r2.fun-ref['lcdm']['chi2'],2))
msk=(a>1/6.)
curve=dict(z=list(1/a[msk][::10]-1),V_over_rhocrit0=list(V[msk][::10]/(h/C)**2),eps_over_rhoc_std=list((eps/((omc/C**2)*a**-3))[msk][::10]),w_DE=list(w[msk][::10]),w_dark_total=list((-V/(eps+V))[msk][::10]))
json.dump(dict(curve=curve,recon_chi2=chi,table=tab,cos=dict(x=list(r.x),chi2=r.fun),bump=dict(x=list(r2.x),chi2=r2.fun)),open(rpath('recon_mimetic.json'),'w'),indent=1)
