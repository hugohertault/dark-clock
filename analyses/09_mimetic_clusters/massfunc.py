"""Abondance cumulée de halos massifs (Sheth-Tormen, spectre Eisenstein-Hu sans oscillations).

L'effondrement sphérique (collapse.py) donne, pour chaque fond, la surdensité initiale δ_i (à a = 0,01, même spectre
primordial pour tous les modèles) qui s'effondre à z. À seuil ν fixé, changer de fond revient à multiplier
l'amplitude par δ_i,ΛCDM(z)/δ_i,modèle(z) :  σ_eff(M, z) = σ_ΛCDM(M, z) · δ_i,ΛCDM / δ_i,modèle.
La masse d'un halo est la masse totale de la coquille à l'effondrement, M = M_ancienne (1 + m_inj/m_old) : la poussière
échangée avec le potentiel est comptée. Approximations : forme du spectre et croissance D(z) de ΛCDM pour la
normalisation absolue (elles se simplifient au premier ordre dans les rapports entre modèles), fonction de masse
universelle. Il s'agit d'une abondance théorique, sans sélection ni dispersion masse-observable.
Sorties principales : N(>M)/N_ΛCDM par modèle, et les rapports à expansion fixée
  mim / w0wa  (reconstruction mimétique contre CPL non couplé) et cos / cos_jumeau (potentiel cosinus contre son jumeau)."""
from darkclock.paths import res as rpath
import numpy as np, json
from scipy.integrate import quad
col=json.load(open(rpath('collapse.json'))); ref=json.load(open(rpath('ref.json')))
h,omc=ref['lcdm']['x']; ob=0.02236; Om=(omc+ob)/h**2; fb=ob/(omc+ob)
def T_EH(k):  # k en h/Mpc, Eisenstein & Hu 1998 sans oscillations
    om=Om*h**2; s=44.5*np.log(9.83/om)/np.sqrt(1+10*(ob)**0.75)
    al=1-0.328*np.log(431*om)*fb+0.38*np.log(22.3*om)*fb**2
    G=Om*h*(al+(1-al)/(1+(0.43*k*h*s)**4)); q=k*(2.7255/2.7)**2/G
    L=np.log(2*np.e+1.8*q); Cc=14.2+731/(1+62.5*q); return L/(L+Cc*q*q)
ns=0.965
def sig(R,amp=1.0):
    f=lambda lk: (lambda k: k**(3+ns)*T_EH(k)**2*(3*(np.sin(k*R)-k*R*np.cos(k*R))/(k*R)**3)**2)(np.exp(lk))
    return np.sqrt(amp*quad(f,np.log(1e-4),np.log(1e2),limit=400)[0]/(2*np.pi**2))
A=(0.811/sig(8.0))**2
rho_m=2.775e11*Om   # h^2 Msun/Mpc^3 -> M en Msun/h, R en Mpc/h
def n_gt(Mmin,s8,zfac=1.0,mscale=1.0):
    # Sheth-Tormen ; zfac = D(z)/D(0) déjà inclus dans s8 ; mscale = masse totale / masse ancienne
    lM=np.linspace(np.log(Mmin/mscale),np.log(1e16),200); M=np.exp(lM)
    R=(3*M/(4*np.pi*rho_m))**(1/3); S=np.array([sig(r) for r in R])*np.sqrt(A)*s8/0.811
    nu=1.686/S; a_=0.707; p=0.3
    fnu=0.3222*np.sqrt(2*a_/np.pi)*nu*np.exp(-a_*nu**2/2)*(1+(a_*nu**2)**(-p))
    dlnsdlnM=np.gradient(np.log(S),lM)
    dndlnM=rho_m/M*fnu*np.abs(dlnsdlnM)
    return np.trapezoid(dndlnM,lM)
KINDS=['lcdm','w0wa','mim','cos_jumeau','cos']
out={}
for z in ['0.0','0.3','0.5','1.0']:
    dl=col['lcdm'][z]['delta_i']; row={}
    for kind in KINDS:
        d=col[kind][z]; s8eff=0.811*dl/d['delta_i']      # au redshift z, rapport des seuils (croissance déjà incluse via ΛCDM)
        row[kind]=dict(sigma8_eff_rel=dl/d['delta_i'],mscale=1+d['inj_c'])
    # croissance ΛCDM approx jusqu'à z pour la normalisation absolue
    Dz={'0.0':1.0,'0.3':0.858,'0.5':0.774,'1.0':0.607}[z]
    for M in [1e14,3e14,1e15]:
        nl=n_gt(M,0.811*Dz)
        for kind in KINDS[1:]:
            r=row[kind]; n=n_gt(M,0.811*Dz*r['sigma8_eff_rel'],mscale=r['mscale'])
            row[kind]['N_sur_NLCDM_M%.0e'%M]=n/nl
        k='N_sur_NLCDM_M%.0e'%M
        row['mim_sur_w0wa_M%.0e'%M]=row['mim'][k]/row['w0wa'][k]; row['cos_sur_jumeau_M%.0e'%M]=row['cos'][k]/row['cos_jumeau'][k]
        # interprétation naïve : toute la poussière mimétique s'agrège, σ8 = 0,617
        row['naif_sigma8_0.617_M%.0e'%M]=n_gt(M,0.617*Dz)/nl
    out[z]=row; print('z=',z,json.dumps(row,indent=None,default=lambda x:round(x,4)))
json.dump(out,open(rpath('massfunc.json'),'w'),indent=1)
