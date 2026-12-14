"""Familles de potentiels V(φ) ajustées à DESI DR2 + Pantheon+ + priors de distance Planck.

Conventions : φ = t ; H_ref = 68 km/s/Mpc fixe l'unité (H0R dans le code), τ = H_ref φ est sans dimension.
Les amplitudes sont en unités de H_ref² (densité critique de référence), les durées en 1/H_ref.
  masse : V = p² H_ref² τ²/2, soit m = p H_ref dans V = m²φ²/2.
La colonne w est l'équation d'état effective de « l'énergie noire » au sens usuel : on retire de H² les
baryons, le rayonnement et une poussière conservée ω_c a⁻³, et w = -1 - (1/3) dln ρ_reste/dln a.
Pour V constant elle vaut -1, alors que le fluide unifié a w_φ = -V/(ε+V).
Le potentiel sans échelle α/φ² est traité à part (sans_echelle) : il suit la densité totale dans chaque ère."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,4000); ob=0.02236; H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json')))
OMC_MIN,OMC_MAX=0.05,0.6   # bornes de ω_c ; une solution en bord est signalée dans la sortie
fams={
 # nom: (vfun(params) , x0, description)
 'nul':      (lambda p: (lambda t:(0.0,0.0)), [], 'V=0 : poussière seule'),
 'const':    (lambda p: (lambda t:(p[0]*H0R**2,0.0)), [0.7], 'V=V0 (Λ à la main)'),
 'masse':    (lambda p: (lambda t:(p[0]**2*H0R**2*(t/T0R)**2/2*1.0, p[0]**2*H0R**2*t/T0R**2)), [1.0], 'V=m²φ²/2'),
 'expo':     (lambda p: (lambda t:(p[0]*H0R**2*np.exp(-t/(p[1]*T0R)), -p[0]*H0R**2*np.exp(-t/(p[1]*T0R))/(p[1]*T0R))), [1.0,1.0], 'V=V0 exp(-φ/τ)'),
 'expo_plus':(lambda p: (lambda t:(p[0]*H0R**2*np.exp(t/(p[1]*T0R)), p[0]*H0R**2*np.exp(t/(p[1]*T0R))/(p[1]*T0R))), [0.3,1.0], 'V=V0 exp(+φ/τ)'),
 'puissance':(lambda p: (lambda t:(p[0]*H0R**2*(t/T0R)**p[1], p[0]*H0R**2*p[1]*(t/T0R)**(p[1]-1)/T0R)), [0.7,0.0], 'V=V0 (φ/t0)^n'),
}
def evalf(name,x,full=False):
    mk,_,_=fams[name]; omc=x[0]; p=x[1:]
    if not (OMC_MIN<omc<OMC_MAX): return 1e10
    H,E,V,T=H_mimetic(lna,omc,mk(p),ob)
    if not np.all(np.isfinite(H)): return 1e10 if not full else None
    o=like.observables(lna,H[:,None],ob,omc+ob); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if not full: return c if np.isfinite(c) else 1e10
    a=np.exp(lna); rhoDE=V; 
    # w effectif de la "énergie noire" en convention standard : tout sauf baryons, radiation et poussière omc a^-3
    rde=H**2-((omc+ob)*a**-3+OMR*a**-4)/C**2
    w=-1-np.gradient(np.log(np.abs(rde)),lna)/3
    iz=lambda z:np.argmin(abs(lna+np.log1p(z)))
    return dict(chi2=c,parts={k:float(o[k][0]) for k in ['cmb','bao','sn']},h=float(H[-1]*C),
      w={str(z):float(w[iz(z)]) for z in [0,0.5,1,2]},eps_min_over_rhoc=float(np.min(E[a>1e-3]/(H[a>1e-3]**2))),
      OmV={str(z):float(V[iz(z)]/H[iz(z)]**2) for z in [0,1,1100]})
res={}
for name,(mk,x0,desc) in fams.items():
    x0=[0.12]+x0
    if len(x0)==1: x=np.array(x0); 
    from scipy.optimize import minimize_scalar
    if name=='nul':
        r=minimize_scalar(lambda o:evalf(name,[o]),bounds=(OMC_MIN,OMC_MAX),method='bounded'); x=np.array([r.x])
    else:
        best=None
        for s in ([x0] + ([[0.12,0.5,-1.0],[0.12,0.5,1.0],[0.12,1.5,-0.5]] if name=='puissance' else [])+([[0.12,1,0.3],[0.12,1,3]] if name.startswith('expo') else [])+([[0.12,0.3],[0.12,3.]] if name=='masse' else [])):
            r=minimize(lambda x:evalf(name,x),s,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=3000))
            if best is None or r.fun<best.fun: best=r
        x=best.x
    out=evalf(name,x,True); 
    if out is None: print(name,'échec'); continue
    out['x']=list(map(float,x)); out['desc']=desc; out['omc_en_bord']=bool(min(x[0]-OMC_MIN,OMC_MAX-x[0])<1e-3); out['dchi2_lcdm']=out['chi2']-ref['lcdm']['chi2']; res[name]=out
    print(name,desc,'x',np.round(x,4),'chi2',round(out['chi2'],2),'Δ',round(out['dchi2_lcdm'],2),'w',{k:round(v,3) for k,v in out['w'].items()},'epsmin',round(out['eps_min_over_rhoc'],3),flush=True)

# ---- potentiel sans échelle V = α/φ²
# Dans une ère en loi de puissance a ∝ t^p : V/ρ_tot = α/p² et la poussière porte la solution particulière
# ε_p = 2α/[(3p-2) t²], soit ε_p = -4α/t² en ère de rayonnement (H² = ρ_r/(1+12α)). On part de cette solution
# à a_i = 1e-6 en lui ajoutant une poussière K a⁻³ ; K et α sont libres (K absorbe la dépendance en a_i).
# La densité de matière vue par les priors CMB est la poussière physique à z = 1090.
AI=1e-6; lnb=np.linspace(np.log(AI),0,4000); ab=np.exp(lnb); irec=int(np.argmin(abs(lnb+np.log(1090.))))
def sans_echelle(K,al,full=False):
    ti=1/(2*np.sqrt(OMR/C**2*AI**-4/(1+12*al)))
    H,E,V,T=H_mimetic(lnb,K-4*al*AI**3/ti**2*C**2,lambda t:(al/t**2,-2*al/t**3),ob,nsub=4,t0=ti)
    if not np.all(np.isfinite(H)): return 1e10
    omc_rec=E[irec]*ab[irec]**3*C**2
    if omc_rec+ob<=0: return 1e10
    o=like.observables(lnb,H[:,None],ob,omc_rec+ob); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if not np.isfinite(c): return 1e10
    return dict(chi2=c,h=float(H[-1]*C),omc_rec=float(omc_rec),eps_min_over_rhotot=float((E/H**2).min()),
                OmV={'0':float(V[-1]/H[-1]**2),'1100':float(V[irec]/H[irec]**2)}) if full else c
prof=[]
for al in [0,1e-4,3e-4,1e-3,2e-3,3e-3,5e-3,7e-3,1e-2,2e-2,3e-2,0.1]:
    Ks=np.linspace(0.005,1.5,150); cs=[sans_echelle(K,al) for K in Ks]; K0=Ks[int(np.argmin(cs))]
    r=minimize_scalar(lambda K:sans_echelle(K,al),bounds=(max(1e-3,K0-0.02),K0+0.02),method='bounded')
    o=sans_echelle(r.x,al,True); o.update(alpha=al,K=float(r.x),dchi2_lcdm=o['chi2']-ref['lcdm']['chi2']); prof.append(o)
    print('sans échelle α=%g'%al,'K',round(r.x,4),'Δ',round(o['dchi2_lcdm'],1),'ε_min/ρ_tot',round(o['eps_min_over_rhotot'],4),'Ω_V(0)',round(o['OmV']['0'],4),flush=True)
bst=min(prof,key=lambda o:o['chi2']); pos=[o for o in prof if o['eps_min_over_rhotot']>=0]
res['sans_echelle']=dict(desc='V=α/φ² (seul potentiel sans échelle)',profil=prof,dchi2_min=bst['dchi2_lcdm'],alpha_min=bst['alpha'],
                         dchi2_min_eps_positif=min(o['dchi2_lcdm'] for o in pos),a_i=AI)
json.dump(res,open(rpath('fit_mimetic.json'),'w'),indent=1)
