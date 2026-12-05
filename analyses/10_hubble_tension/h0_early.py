"""B. Phase précoce mimétique : V(φ) a une bosse près de z_c (énergie noire précoce), puis V = Λ tard.
Exact en ln a :  ε a^3 = ω_c,early/C^2 - ∫ a^3 (dV/dln a) dln a ;  bilan net : Δω_c = 3∫ a^3 V dln a > 0
=> l'énergie de la bosse est RENDUE à la matière noire (contrairement à l'EDE axionique qui se dilue en a^-6).
ATTENTION : priors de distance CMB (R, l_A, ω_b) valables pour une physique précoce standard : test seulement indicatif."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as L
from darkclock.constants import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236; d=lna[1]-lna[0]
H0S=(73.04,1.04)
def model(h,omc,f,zc,s):
    lac=-np.log1p(zc); rtot_c=((omc+ob)*np.exp(-3*lac)+OMR*np.exp(-4*lac))/C**2
    Vb=f*rtot_c*np.exp(-0.5*((lna-lac)/s)**2)
    dV=np.gradient(Vb,lna)
    y=omc/C**2-np.concatenate([[0],np.cumsum(0.5*(a[1:]**3*dV[1:]+a[:-1]**3*dV[:-1])*d)])
    eps=y*a**-3; rb=ob/C**2*a**-3; rr=OMR/C**2*a**-4
    Lam=(h/C)**2-rb[-1]-rr[-1]-eps[-1]-Vb[-1]
    H2=rb+rr+eps+Vb+Lam
    if np.any(H2<=0) or np.any(eps<0): return None
    return np.sqrt(H2),eps,Vb,y[-1]*C**2
def chi(p,prior,zc):
    h,omc,f,s=p
    if not (0<=f<0.5 and 0.05<s<2 and 0.08<omc<0.16): return 1e10
    m=model(h,omc,f,zc,s)
    if m is None: return 1e10
    H,eps,V,omc_late=m
    o=L.observables(lna,H[:,None],ob,omc_late+ob,om_early=omc+ob)
    c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if prior: c+=((100*h-H0S[0])/H0S[1])**2
    return c if np.isfinite(c) else 1e10
res={}
for zc in [1500,3500,8000]:
    for prior in [False,True]:
        best=None
        for x0 in [[0.69,0.12,0.05,0.5],[0.71,0.125,0.1,0.3],[0.70,0.115,0.1,0.8]]:
            r=minimize(chi,x0,args=(prior,zc),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
            if best is None or r.fun<best.fun: best=r
        h,omc,f,s=best.x; m=model(h,omc,f,zc,s); c0=chi(best.x,False,zc)
        res[f'{zc}_{prior}']=dict(x=list(map(float,best.x)),H0=100*h,chi2=float(best.fun),chi2_donnees=c0,omc_early=omc,omc_late=m[3])
        print('z_c',zc,'SH0ES' if prior else 'sans','H0=%.2f f=%.3f s=%.2f ωc tôt %.4f -> tard %.4f  χ²tot %.2f χ²données %.2f (ΛCDM 1422.03)'%(100*h,f,s,omc,m[3],best.fun,c0),flush=True)
json.dump(res,open(rpath('h0_early.json'),'w'),indent=1)
