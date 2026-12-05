from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as like
from darkboson.mimetic import H_mimetic
from darkboson.constants import C, OMR
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,4000); ob=0.02236; H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json')))
fams={
 # nom: (vfun(params) , x0, description)
 'nul':      (lambda p: (lambda t:(0.0,0.0)), [], 'V=0 : poussière seule'),
 'const':    (lambda p: (lambda t:(p[0]*H0R**2,0.0)), [0.7], 'V=V0 (Λ à la main)'),
 'sans_echelle': (lambda p: (lambda t:(p[0]/t**2, -2*p[0]/t**3)), [0.05], 'V=α/φ² (seul potentiel sans échelle)'),
 'masse':    (lambda p: (lambda t:(p[0]**2*H0R**2*(t/T0R)**2/2*1.0, p[0]**2*H0R**2*t/T0R**2)), [1.0], 'V=m²φ²/2'),
 'expo':     (lambda p: (lambda t:(p[0]*H0R**2*np.exp(-t/(p[1]*T0R)), -p[0]*H0R**2*np.exp(-t/(p[1]*T0R))/(p[1]*T0R))), [1.0,1.0], 'V=V0 exp(-φ/τ)'),
 'expo_plus':(lambda p: (lambda t:(p[0]*H0R**2*np.exp(t/(p[1]*T0R)), p[0]*H0R**2*np.exp(t/(p[1]*T0R))/(p[1]*T0R))), [0.3,1.0], 'V=V0 exp(+φ/τ)'),
 'puissance':(lambda p: (lambda t:(p[0]*H0R**2*(t/T0R)**p[1], p[0]*H0R**2*p[1]*(t/T0R)**(p[1]-1)/T0R)), [0.7,0.0], 'V=V0 (φ/t0)^n'),
}
def evalf(name,x,full=False):
    mk,_,_=fams[name]; omc=x[0]; p=x[1:]
    if not (0.05<omc<0.2): return 1e10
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
        r=minimize_scalar(lambda o:evalf(name,[o]),bounds=(0.06,0.19),method='bounded'); x=np.array([r.x])
    else:
        best=None
        for s in ([x0] + ([[0.12,0.5,-1.0],[0.12,0.5,1.0],[0.12,1.5,-0.5]] if name=='puissance' else [])+([[0.12,1,0.3],[0.12,1,3]] if name.startswith('expo') else [])+([[0.12,0.01],[0.12,0.2]] if name=='sans_echelle' else [])+([[0.12,0.3],[0.12,3.]] if name=='masse' else [])):
            r=minimize(lambda x:evalf(name,x),s,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=3000))
            if best is None or r.fun<best.fun: best=r
        x=best.x
    out=evalf(name,x,True); 
    if out is None: print(name,'échec'); continue
    out['x']=list(map(float,x)); out['desc']=desc; out['dchi2_lcdm']=out['chi2']-ref['lcdm']['chi2']; res[name]=out
    print(name,desc,'x',np.round(x,4),'chi2',round(out['chi2'],2),'Δ',round(out['dchi2_lcdm'],2),'w',{k:round(v,3) for k,v in out['w'].items()},'epsmin',round(out['eps_min_over_rhoc'],3),flush=True)
json.dump(res,open(rpath('fit_mimetic.json'),'w'),indent=1)
