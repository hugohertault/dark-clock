"""Puits mimétique V<0 : ρ_sombre a³ = ω_c,tard + Δω·S(x), S = 1/(1+e^{2(x-x_c)/s}), x = ln a.
p = -V = -Δω a⁻³ S'/3 > 0. Priors compressés CMB + DESI DR2 + Pantheon+ (± SH0ES). Indicatif."""
import sys; sys.path.insert(0,'/tmp/ev')
import numpy as np, json, like_k as L
from model import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236
H0S=(73.04,1.04)
def S(x,xc,s): return 0.5*(1-np.tanh((x-xc)/s))
def H_of(h,omc,dw,zc,s):
    xc=-np.log1p(zc); rd=(omc+dw*S(lna,xc,s))*a**-3
    lam=h**2-ob-omc-OMR-dw*S(0,xc,s)
    return np.sqrt(ob*a**-3+OMR*a**-4+rd+lam)/C
def chi(p,prior,zc,s,fix_dw=None):
    if fix_dw is None: h,omc,dw=p
    else: (h,omc),dw=p,fix_dw
    if not(0.5<h<0.9 and 0.08<omc<0.16 and 0<=dw<0.15): return 1e10
    H=H_of(h,omc,dw,zc,s)
    from like_k import zstar
    xc=-np.log1p(zc)
    zs=1090.; ome=omc+ob+dw*S(-np.log1p(zs),xc,s)
    o=L.observables(lna,H[:,None],ob,omc+ob,om_early=ome)
    c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if prior: c+=((100*h-H0S[0])/H0S[1])**2
    return c if np.isfinite(c) else 1e10
if __name__=='__main__':
    res={}
    r0=minimize(lambda p:chi(list(p)+[0],False,3000,0.3),[0.68,0.119],method='Nelder-Mead'); print('LCDM',r0.x,r0.fun)
    r1=minimize(lambda p:chi(list(p)+[0],True,3000,0.3),[0.68,0.119],method='Nelder-Mead'); print('LCDM+SH0ES',r1.x,r1.fun, chi(list(r1.x)+[0],False,3000,.3))
    res['lcdm']=dict(H0=100*r0.x[0],chi2=r0.fun); res['lcdm_sh0es']=dict(H0=100*r1.x[0],chi2=r1.fun)
    for zc in [2000,5000,10000,30000]:
        for s in [0.1,0.3]:
            for prior in [False,True]:
                best=None
                for x0 in [[0.69,0.12,0.01],[0.71,0.12,0.04],[0.73,0.12,0.08]]:
                    r=minimize(chi,x0,args=(prior,zc,s),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=8000))
                    if best is None or r.fun<best.fun: best=r
                h,omc,dw=best.x; cd=chi(best.x,False,zc,s)
                res[f'{zc}_{s}_{prior}']=dict(H0=100*h,omc=omc,dw=dw,chi2=float(best.fun),chi2_data=cd)
                print(zc,s,'SH0ES' if prior else 'sans','H0=%.2f ωc=%.4f Δω=%.4f χ²tot=%.2f χ²données=%.2f'%(100*h,omc,dw,best.fun,cd),flush=True)
    json.dump(res,open('/tmp/ev/mimwell.json','w'),indent=1)
