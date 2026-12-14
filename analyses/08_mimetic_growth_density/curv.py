"""Courbure spatiale libre avec la vraisemblance comprimée (BAO DESI DR2 + Pantheon+ + priors de distance Planck).
Le paramètre ajusté est Ω_k (noté Ok) ; la vraisemblance reçoit la densité physique de courbure ok = Ω_k h².
L'incertitude sur Ω_k vient du profil de χ² (les autres paramètres sont réajustés à chaque valeur) : parabole
ajustée aux sept points du profil, σ = 1/sqrt(courbure)."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as L
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); ob=0.02236
def chi2(p,mod):
    if mod=='lcdm': h,omc,Ok=p; w0,wa=-1,0
    else: h,omc,Ok,w0,wa=p
    if w0+wa>=0: return 1e10
    ok=Ok*h**2; H=L.H_w0wa(lna,h,omc,ob,w0,wa,ok)
    if not np.all(np.isfinite(H)): return 1e10
    o=L.observables(lna,H[:,None],ob,omc+ob,ok); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0]); return c if np.isfinite(c) else 1e10
print('contrôle Ωk=0 :',chi2([0.6831125,0.1196786,0.0],'lcdm'))
res={}
for mod,x0 in [('lcdm',[0.683,0.1197,0.0]),('w0wa',[0.678,0.1208,0.0,-0.85,-0.56])]:
    r=minimize(chi2,x0,args=(mod,),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
    r=minimize(chi2,r.x,args=(mod,),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
    # profil 1D en Ωk
    i=2; prof=[]
    for Ok in r.x[2]+np.array([-0.006,-0.004,-0.002,0,0.002,0.004,0.006]):
        rr=minimize(lambda q:chi2(np.insert(q,2,Ok),mod),np.delete(r.x,2),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000)); prof.append((float(Ok),float(rr.fun)))
    pa=np.polyfit([q[0] for q in prof],[q[1] for q in prof],2); sig=float(1/np.sqrt(pa[0]))
    res[mod]=dict(x=list(map(float,r.x)),chi2=float(r.fun),profil=prof,Omega_k=float(r.x[2]),sigma_Omega_k=sig,
                  Omega_k_h2=float(r.x[2]*r.x[0]**2),h=float(r.x[0]),ecart_a_zero_sigma=float(r.x[2]/sig)); print('Ω_k = %.5f ± %.5f, Ω_k h² = %.5f'%(r.x[2],sig,r.x[2]*r.x[0]**2)); print(mod,np.round(r.x,4),round(r.fun,2),[(round(a,4),round(b-r.fun,2)) for a,b in prof],flush=True)
json.dump(res,open(rpath('curv.json'),'w'),indent=1)
