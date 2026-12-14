"""Bosse gaussienne V = V∞ + A exp[-(φ-φ_c)²/(2s²)] : ajustement résolu en temps.

Une bosse plus étroite que le pas d'intégration n'est pas résolue et son χ² dépend alors de la grille.
On impose donc s ≥ S_MIN, on parcourt chaque intervalle de ln a en NSUB pas (au moins ~10 pas par largeur
à basse z), on exige ε ≥ 0 sur toute l'histoire, et on contrôle l'optimum en doublant la résolution.
Paramètres : ω_c, A et V∞ en unités de H_ref² (H_ref = 68 km/s/Mpc), φ_c et s en unités de 1/H_ref."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C
from scipy.optimize import minimize
N=6000; NSUB=4; S_MIN=0.01                      # 0,01/H_ref ≈ 144 millions d'années
lna=np.linspace(np.log(1e-8),0,N); ob=0.02236; H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json')))
def vmk(x):
    A,tc,s,v0=x[1:]
    def f(tt):
        g=A*H0R**2*np.exp(-0.5*((tt/T0R-tc)/s)**2)
        return g+v0*H0R**2, -g*(tt/T0R-tc)/s**2/T0R
    return f
def chi2(x,nsub=NSUB,full=False):
    if not (0.05<x[0]<0.2) or x[3]<S_MIN or x[3]>2 or not (0<x[2]<1.2): return 1e10
    H,E,V,T=H_mimetic(lna,x[0],vmk(x),ob,nsub)
    if not np.all(np.isfinite(H)) or (E.min()<0 and not full): return 1e10
    o=like.observables(lna,H[:,None],ob,x[0]+ob); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
    if full: return c,float((E/H**2).min()),{k:float(o[k][0]) for k in ['cmb','bao','sn']}
    return c if np.isfinite(c) else 1e10
if __name__=='__main__':
    import sys
    best=None
    for x0 in ([] if len(sys.argv)>1 else [[0.12,0.2,0.5,0.15,0.6],[0.12,0.15,0.4,0.05,0.6],[0.12,-0.2,0.6,0.3,0.75],[0.12,0.3,0.8,0.3,0.5],[0.12,1.0,0.5,0.02,0.63]]):
        r=minimize(chi2,x0,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=4000))
        print('départ',x0,'->',np.round(r.x,4),round(r.fun,3),flush=True)
        if best is None or r.fun<best.fun: best=r
    if best is None:      # python bump_check.py x0 x1 x2 x3 x4 : réévalue un point donné sans réajuster
        class _B: pass
        best=_B(); best.x=np.array(list(map(float,sys.argv[1:6])))
    c1,e1,parts=chi2(best.x,NSUB,True); c2,e2,_=chi2(best.x,2*NSUB,True); c3,e3,_=chi2(best.x,4*NSUB,True)
    A,tc,s,v0=best.x[1:]
    out=dict(x=list(map(float,best.x)),chi2=c1,parts=parts,dchi2_lcdm=c1-ref['lcdm']['chi2'],parametres_en_plus=3,
             largeur_Gyr=float(s*T0R*3.26156e-3),centre_Gyr=float(tc*T0R*3.26156e-3),
             eps_min_sur_rho_tot={str(NSUB):e1,str(2*NSUB):e2,str(4*NSUB):e3},
             chi2_selon_resolution={str(NSUB):c1,str(2*NSUB):c2,str(4*NSUB):c3},s_min=S_MIN)
    print(json.dumps(out,indent=1))
    json.dump(out,open(rpath('bump_check.json'),'w'),indent=1)
