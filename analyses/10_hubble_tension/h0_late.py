"""A. Potentiel mimétique tardif libre = n'importe quel H(z) tardif (dégénérescence). On le représente par
une densité d'énergie noire effective libre par paliers en z (4 noeuds, interpolation en ln a) + prior SH0ES."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.constants import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236
H0S=(73.04,1.04)   # SH0ES 2022 ; 2025 : 73.49 ± 0.93
def H_nodes(h,omc,q):  # q = ρ_DE(z_k)/ρ_DE(0) aux noeuds z = 0.5,1,1.5,2.5 ; constant au-delà de 2.5
    zn=np.array([0,0.5,1,1.5,2.5]); vals=np.concatenate([[1.0],q])
    if np.any(vals<=0): return None
    x=-np.log1p(zn); ode=h**2-omc-ob-OMR
    lr=np.interp(lna,x[::-1],np.log(vals)[::-1])   # hors intervalle : valeur du dernier noeud
    return np.sqrt((omc+ob)*a**-3+OMR*a**-4+ode*np.exp(lr))/C
def chi(p,model,prior):
    if model=='lcdm': h,omc=p; H=like.H_w0wa(lna,h,omc,ob)
    elif model=='w0wa': h,omc,w0,wa=p; H=like.H_w0wa(lna,h,omc,ob,w0,wa) if w0+wa<0 else None
    else: h,omc=p[:2]; H=H_nodes(h,omc,p[2:])
    if H is None or not np.all(np.isfinite(H)): return 1e10
    o=like.observables(lna,H[:,None],ob,omc+ob); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if prior: c+=((100*h-H0S[0])/H0S[1])**2
    return c if np.isfinite(c) else 1e10
res={}
for model,x0 in [('lcdm',[0.683,0.1197]),('w0wa',[0.678,0.1208,-0.85,-0.56]),('noeuds',[0.68,0.12,1,1,1,1])]:
    for prior in [False,True]:
        x=list(x0); x[0]=0.70 if prior else x[0]
        r=minimize(chi,x,args=(model,prior),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=40000))
        r=minimize(chi,r.x,args=(model,prior),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=40000))
        c0=chi(r.x,model,False); res[f'{model}_{prior}']=dict(x=list(map(float,r.x)),chi2=float(r.fun),chi2_sans_prior=c0,H0=100*r.x[0],tension_sigma=(H0S[0]-100*r.x[0])/H0S[1])
        print(model,'prior SH0ES' if prior else 'sans prior','H0=%.2f'%(100*r.x[0]),'chi2 total %.2f'%r.fun,'chi2 données %.2f'%c0,np.round(r.x,3),flush=True)
json.dump(res,open(rpath('h0_late.json'),'w'),indent=1)
