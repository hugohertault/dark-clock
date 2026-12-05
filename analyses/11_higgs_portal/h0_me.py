"""Portail de Higgs mimétique : v(φ=t) => m_e(t). Effet principal sur les observables de fond : 1+z_* et 1+z_drag ∝ m_e.
Approximation : on néglige σ_T ∝ m_e^-2 (amortissement) et la validité réduite des priors de distance CMB.
Comparaison : analyse complète ACT DR6+Planck+DESI DR2+Pantheon+ (arXiv:2508.09025) : m_e/m_e0 = 1.0078 ± 0.0047, H0 = 69.41 ± 0.68."""
from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as L
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); ob=0.02236; H0S=(73.04,1.04)
def chi(p,model,prior):
    if model=='lcdm_me': h,omc,d=p; w0,wa,Ok=-1,0,0
    elif model=='w0wa_me': h,omc,d,w0,wa=p; Ok=0
    elif model=='lcdm_me_k': h,omc,d,Ok=p; w0,wa=-1,0
    elif model=='lcdm': h,omc=p; d=0; w0,wa,Ok=-1,0,0
    if w0+wa>=0 or abs(d)>0.2: return 1e10
    ok=Ok*h**2; H=L.H_w0wa(lna,h,omc,ob,w0,wa,ok)
    if not np.all(np.isfinite(H)): return 1e10
    o=L.observables(lna,H[:,None],ob,omc+ob,ok,dme=d); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if prior: c+=((100*h-H0S[0])/H0S[1])**2
    return c if np.isfinite(c) else 1e10
res={}
for model,x0 in [('lcdm',[0.683,0.12]),('lcdm_me',[0.69,0.12,0.01]),('lcdm_me_k',[0.69,0.12,0.01,0.0]),('w0wa_me',[0.69,0.12,0.01,-0.9,-0.4])]:
    for prior in [False,True]:
        x=list(x0); x[0]=0.71 if prior else x[0]
        r=minimize(chi,x,args=(model,prior),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=40000))
        r=minimize(chi,r.x,args=(model,prior),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=40000))
        c0=chi(r.x,model,False)
        res[f'{model}_{prior}']=dict(x=list(map(float,r.x)),H0=100*r.x[0],chi2=float(r.fun),chi2_donnees=c0)
        print(model,'SH0ES' if prior else 'sans','H0=%.2f'%(100*r.x[0]),'params',np.round(r.x,4),'χ²tot %.2f χ²données %.2f'%(r.fun,c0),flush=True)
# profil en δ (ΛCDM + m_e, sans SH0ES) pour l'erreur
prof=[]
for d in [-0.01,0,0.01,0.02,0.03,0.04]:
    rr=minimize(lambda q:chi([q[0],q[1],d],'lcdm_me',False),[0.68+0.5*d*1.5,0.12+d*0.1],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
    prof.append((d,float(rr.fun),float(100*rr.x[0]))); print('δ=%.2f χ²=%.2f H0=%.2f'%prof[-1])
res['profil_lcdm_me']=prof
json.dump(res,open(rpath('h0_me.json'),'w'),indent=1)
