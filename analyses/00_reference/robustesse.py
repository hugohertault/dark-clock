"""Sensibilité de Δχ² (CPL et cosinus, par rapport à ΛCDM) aux hypothèses de la vraisemblance de référence.

Référence : 1590 courbes de lumière Pantheon+ (z_HD > 0,01), ω_b fixé à 0,02236.
Variantes : ω_b libre (contraint par le prior de distance) ; exclusion des 10 lignes marquées IS_CALIBRATOR
dans cet intervalle de redshift (1580 courbes). Chaque Δχ² est pris par rapport au ΛCDM réajusté sur le même
échantillon avec les mêmes hypothèses ; les χ² absolus ne se comparent pas entre échantillons."""
from darkclock.paths import res as rpath, DATA
import numpy as np, json, os
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C
lna=np.linspace(np.log(1e-8),0,6000); H0R=0.68/C; T0R=1/H0R; OB0=0.02236
ref=json.load(open(rpath('ref.json'))); xcos=json.load(open(rpath('recon_mimetic.json')))['cos']['x']
def tot(H,ob,om):
    if not np.all(np.isfinite(H)): return 1e10
    o=like.observables(lna,H[:,None],ob,om); c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0]); return c if np.isfinite(c) else 1e10
def f_std(p,ob_libre,cpl):
    ob=p[-1] if ob_libre else OB0; h,omc=p[0],p[1]; w0,wa=(p[2],p[3]) if cpl else (-1,0)
    if w0+wa>=0 or not (0.015<ob<0.03): return 1e10
    return tot(like.H_w0wa(lna,h,omc,ob,w0,wa),ob,omc+ob)
def f_cos(p,ob_libre):
    ob=p[-1] if ob_libre else OB0
    if not (0.05<p[0]<0.2) or not (0.015<ob<0.03): return 1e10
    vf=lambda t:(p[1]*H0R**2*(1+np.cos(t/(p[2]*T0R)+p[3])),-p[1]*H0R**2*np.sin(t/(p[2]*T0R)+p[3])/(p[2]*T0R))
    return tot(H_mimetic(lna,p[0],vf,ob)[0],ob,p[0]+ob)
def fit(f,x0,args):
    r=minimize(f,x0,args=args,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
    r=minimize(f,r.x,args=args,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000)); return r
def serie(nom):
    out={}
    for ob_libre in [False,True]:
        ext=[OB0] if ob_libre else []
        l=fit(f_std,list(ref['lcdm']['x'])+ext,(ob_libre,False)); c=fit(f_std,list(ref['w0wa']['x'])+ext,(ob_libre,True)); k=fit(f_cos,list(xcos)+ext,(ob_libre,))
        out['omega_b libre' if ob_libre else 'omega_b fixe']=dict(chi2_lcdm=float(l.fun),dchi2_cpl=float(c.fun-l.fun),dchi2_cos=float(k.fun-l.fun),
                                                                  omega_b=float(l.x[-1]) if ob_libre else OB0)
        print(nom,'ω_b libre' if ob_libre else 'ω_b fixé','χ²_ΛCDM %.3f  Δχ² CPL %+.2f  cosinus %+.2f'%(l.fun,c.fun-l.fun,k.fun-l.fun),flush=True)
    return out
res={'1590 courbes (référence)':serie('1590')}
# variante : sans les lignes IS_CALIBRATOR
sn=pd.read_csv(os.path.join(DATA,'pp.dat'),sep=r'\s+'); n=len(sn); cov=np.fromfile(os.path.join(DATA,'pp.cov'),sep=' ')[1:].reshape(n,n)
m=(sn.zHD.values>0.01)&(sn.IS_CALIBRATOR.values==0)
like.zs=sn.zHD.values[m]; like.zh=sn.zHEL.values[m]; like.mb=sn.m_b_corr.values[m]
like.L=cholesky(cov[np.ix_(m,m)],lower=True); like.u=solve_triangular(like.L,np.ones(m.sum()),lower=True); like.uu=like.u@like.u
res['%d courbes (sans IS_CALIBRATOR)'%m.sum()]=serie(str(m.sum()))
json.dump(res,open(rpath('robustesse.json'),'w'),indent=1)
