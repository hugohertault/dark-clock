"""Reconstruction mimétique du fond CPL ajusté, et potentiel cosinus.

1) Reconstruction : pour l'histoire CPL de notre ajustement (ref.json), V = -w ρ_DE et ε = ρ_c + (1+w) ρ_DE
   satisfont l'équation d'échange ; H(z) est reproduit par construction. On vérifie ε > 0 et on repère deux
   événements distincts : le maximum de V (3w(1+w) + a w_a = 0) et le passage de w_DE par -1.
2) Cosinus V = V0 [1 + cos(φ/f + θ)] : ajustement (Nelder-Mead, quatre départs, 0,05 < ω_c < 0,2, autres
   paramètres libres), incertitudes par la matrice hessienne de χ² au minimum, équation d'état effective,
   positivité de ε sur le passé et prolongement du même potentiel dans le futur jusqu'à ε = 0.
Unités : H_ref = 68 km/s/Mpc ; V0 en H_ref², f en 1/H_ref."""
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
for z in [3,2,1.5,1,0.7833,0.5,0.3673,0.2,0]:
    i=iz(z); tab.append(dict(z=z,t_Gyr=float(t[i]*MPC_GYR),V_over_rhocrit0=float(V[i]/(h/C)**2),eps_over_rhoc_std=float(eps[i]/((omc/C**2)*a[i]**-3)),dVdt_sign=int(np.sign(dVdt[i]))))
    print(tab[-1])
from scipy.optimize import brentq
a_vmax=brentq(lambda x:3*(w0+wa*(1-x))*(1+w0+wa*(1-x))+x*wa,0.2,1.0); a_cross=1+(1+w0)/wa     # maximum de V ; w_DE = -1
ratio=eps/((omc/C**2)*a**-3); imin=int(np.argmin(np.where(a>0.1,ratio,np.inf)))
evenements=dict(z_max_V=1/a_vmax-1,z_wDE_moins1=1/a_cross-1,eps_sur_rhoc_min=float(ratio[imin]),z_min_eps=float(1/a[imin]-1),
                eps_sur_rhoc_0=float(ratio[-1]),hausse_depuis_min=float(ratio[-1]/ratio[imin]-1),exces_sur_reference=float(ratio[-1]-1),
                eps_sur_rho_tot_min=float((eps/Hw**2)[a>1e-3].min()))
print('événements :',evenements)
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
xb=r.x; H,E,Vc,T=H_mimetic(lna,xb[0],cosv(xb[1:]),ob)
rde=H**2-((xb[0]+ob)*a**-3+OMR*a**-4)/C**2; weff=-1-np.gradient(np.log(rde),lna)/3     # énergie noire effective (poussière de référence ω_c a⁻³ retirée)
# incertitudes : hessienne de χ² par différences finies centrées, covariance = 2 H⁻¹
fchi=lambda x: float(sum(like.observables(lna,H_mimetic(lna,x[0],cosv(x[1:]),ob)[0][:,None],ob,x[0]+ob)[k][0] for k in ['cmb','bao','sn']))
st=np.array([2e-4,5e-3,4e-3,2e-2]); n=4; Hs=np.zeros((n,n)); f0=fchi(xb)
for i in range(n):
    for j in range(i,n):
        ei=np.eye(n)[i]*st[i]; ej=np.eye(n)[j]*st[j]
        Hs[i,j]=Hs[j,i]=(fchi(xb+ei+ej)-fchi(xb+ei-ej)-fchi(xb-ei+ej)+fchi(xb-ei-ej))/(4*st[i]*st[j])
cov=2*np.linalg.inv(Hs); sig=np.sqrt(np.diag(cov)); corr=cov/np.outer(sig,sig)
print('cosinus : σ(ω_c, V0, f, θ) =',np.round(sig,4)); print('corrélations :\n',np.round(corr,2))
# prolongement dans le futur avec le même potentiel : époque où ε s'annule
lnf=np.linspace(np.log(1e-8),np.log(4.0),8000); Hf,Ef,Vf,Tf=H_mimetic(lnf,xb[0],cosv(xb[1:]),ob); af=np.exp(lnf)
neg=np.where((Ef<=0)&(af>1))[0]; i0=int(np.argmin(abs(lnf)))
futur=dict(a_eps_nul=float(af[neg[0]]),Gyr_apres_aujourdhui=float((Tf[neg[0]]-Tf[i0])*MPC_GYR)) if len(neg) else None
print('prolongement futur du cosinus : ε = 0 à',futur)
cos=dict(x=list(map(float,xb)),chi2=float(r.fun),dchi2_lcdm=float(r.fun-ref['lcdm']['chi2']),noms=['omega_c','V0/H_ref^2','f H_ref','theta'],
         sigma=list(map(float,sig)),correlation=[list(map(float,c)) for c in corr],h=float(H[-1]*C),
         V0_sur_rhocrit0=float(xb[1]*H0R**2/H[-1]**2),f_H0=float(xb[2]*T0R*H[-1]),
         w_eff={str(z):float(weff[iz(z)]) for z in [0,0.5,1,2]},eps_min_sur_rho_tot_passe=float((E/H**2)[a>1e-3].min()),
         eps_sur_rhoc={str(z):float(E[iz(z)]/((xb[0]/C**2)*a[iz(z)]**-3)) for z in [0,0.5,1,2]},futur=futur)
print('cosinus :',{k:v for k,v in cos.items() if k not in ('correlation',)})
msk=(a>1/6.)
sub=lambda arr: list(arr[msk][::10])+[float(arr[-1])]          # la courbe exportée va jusqu'à z = 0
curve=dict(z=sub(1/a-1),V_over_rhocrit0=sub(V/(h/C)**2),eps_over_rhoc_std=sub(ratio),w_DE=sub(w),w_dark_total=sub(-V/(eps+V)))
json.dump(dict(curve=curve,recon_chi2=chi,table=tab,evenements=evenements,cos=cos),open(rpath('recon_mimetic.json'),'w'),indent=1)
