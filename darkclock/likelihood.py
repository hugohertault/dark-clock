"""Vraisemblance commune à toutes les analyses : DESI DR2 BAO + Pantheon+ + priors de distance CMB.

- BAO : DESI DR2, desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt (CobayaSampler/bao_data)
- SN  : Pantheon+ (Brout et al. 2022), z_HD > 0,01 (1590 courbes de lumière), distances céphéides non utilisées ; magnitude absolue
        marginalisée analytiquement (prior plat) : χ² = rᵀC⁻¹r − (uᵀC⁻¹r)²/(uᵀC⁻¹u)
- CMB : priors de distance Planck 2018 (Chen, Huang, Wang 2019) sur (R, l_A, ω_b), n_s marginalisé
        z_* et z_drag : ajustements de Hu & Sugiyama (1996) / Eisenstein & Hu (1998), recalés
        (facteurs FS, FD) sur r_s(z_*) = 144,43 Mpc et r_d = 147,09 Mpc de Planck 2018.

observables(lna, H, ob, om, ok=0, om_early=None, dme=0) prend une grille ln a et H(a) [1/Mpc]
de forme (N, n) (n histoires vectorisées) et renvoie les χ² par sonde.
Options : ok = Ω_k h² (courbure) ; om_early = ω_m utilisé pour z_*, z_drag ; dme = δm_e/m_e
(1 + z_* ∝ m_e). Lancer `python data/fetch_data.py` avant le premier usage.
"""
import os
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from .constants import C, OMG, OMR
from .paths import DATA
D = DATA + os.sep
for _f in ['desi_gaussian_bao_ALL_GCcomb_mean.txt', 'desi_gaussian_bao_ALL_GCcomb_cov.txt', 'pp.dat', 'pp.cov']:
    if not os.path.exists(D + _f):
        raise FileNotFoundError(f"{D+_f} absent : lancer d'abord `python data/fetch_data.py`")
# ---- BAO DESI DR2
bz=[];bv=[];bq=[]
for l in open(D+'desi_gaussian_bao_ALL_GCcomb_mean.txt'):
    if l.startswith('#'): continue
    z,v,q=l.split(); bz.append(float(z)); bv.append(float(v)); bq.append(q)
bz=np.array(bz); bv=np.array(bv); bcov=np.loadtxt(D+'desi_gaussian_bao_ALL_GCcomb_cov.txt'); bicov=np.linalg.inv(bcov)
# ---- SN Pantheon+ (no SH0ES calibrators), z>0.01
import pandas as pd
sn=pd.read_csv(D+'pp.dat',sep=r'\s+')
n=len(sn); cov=np.fromfile(D+'pp.cov',sep=' ')
assert int(cov[0])==n; cov=cov[1:].reshape(n,n)
m=(sn.zHD.values>0.01)
zs=sn.zHD.values[m]; zh=sn.zHEL.values[m]; mb=sn.m_b_corr.values[m]
L=cholesky(cov[np.ix_(m,m)],lower=True)
u=solve_triangular(L,np.ones(m.sum()),lower=True); uu=u@u
# ---- CMB distance priors (Chen, Huang, Wang 2019), n_s marginalised
cm=np.array([1.7502,301.471,0.02236]); cs=np.array([0.0046,0.0895,0.00015])
cr=np.array([[1,.46,-.66],[.46,1,-.33],[-.66,-.33,1]]); cicov=np.linalg.inv(cr*np.outer(cs,cs))
def zstar(ob,om):
    g1=0.0783*ob**-0.238/(1+39.5*ob**0.763); g2=0.560/(1+21.1*ob**1.81)
    return 1048*(1+0.00124*ob**-0.738)*(1+g1*om**g2)
def zdrag(ob,om):
    b1=0.313*om**-0.419*(1+0.607*om**0.674); b2=0.238*om**0.223
    return 1291*om**0.251/(1+0.659*om**0.828)*(1+b1*ob**b2)
FD=147.09/150.720; FS=144.43/144.239
def observables(lna,H,ob,om,ok=0.0,om_early=None,dme=0.0):
    ome=om if om_early is None else om_early
    """lna (N,), H (N,ns) in 1/Mpc. returns chi2 parts arrays (ns,)"""
    a=np.exp(lna)[:,None]; d=lna[1]-lna[0]
    # comoving distance from today: chi(a)=int_a^1 dlna/(aH)
    f=1/(a*H)
    cum=np.concatenate([np.zeros((1,H.shape[1])),np.cumsum(0.5*(f[1:]+f[:-1])*d,axis=0)])
    chi=cum[-1]-cum   # (N,ns)
    if ok!=0.0:
        K=np.sqrt(abs(ok))/C   # sqrt(|Omega_k| h^2) * 100/c  [1/Mpc]
        chi=np.sinh(K*chi)/K if ok>0 else np.sin(K*chi)/K
    def interp(arr,z):
        x=-np.log1p(np.asarray(z)); i=np.clip(np.searchsorted(lna,x)-1,0,len(lna)-2)
        w=((x-lna[i])/d)[:,None]; return arr[i]*(1-w)+arr[i+1]*w
    Rb=3*ob/(4*OMG)*a; cs_=1/np.sqrt(3*(1+Rb))
    g=cs_*f; rcum=np.concatenate([np.zeros((1,H.shape[1])),np.cumsum(0.5*(g[1:]+g[:-1])*d,axis=0)])
    # add r_s contribution before lna0 (radiation era analytic ~ a/(a^2H) ~ const): approx g[0]*1 (int_0^a0 dlna/(aH) = 1/(a0 H0) for rad.)
    rcum=rcum+ (g[0]/1.0)
    zs_=(1+zstar(ob,ome))*(1+dme)-1; zd_=(1+zdrag(ob,ome))*(1+dme)-1   # 1+z_* ∝ m_e (énergies atomiques)
    rs=FS*interp(rcum,[zs_])[0]; rd=FD*interp(rcum,[zd_])[0]
    DMs=interp(chi,[zs_])[0]
    R=np.sqrt(om)/C*DMs; lA=np.pi*DMs/rs
    dc=np.stack([R-cm[0],lA-cm[1],np.full_like(R,ob-cm[2])])
    chi2c=np.einsum('in,ij,jn->n',dc,cicov,dc)
    # BAO
    DM=interp(chi,bz); Hz=interp(H,bz)
    DH=1/Hz; DV=(bz[:,None]*DM**2*DH)**(1/3)
    th=np.where(np.array(bq)[:,None]=='DM_over_rs',DM,np.where(np.array(bq)[:,None]=='DH_over_rs',DH,DV))/rd
    db=th-bv[:,None]; chi2b=np.einsum('in,ij,jn->n',db,bicov,db)
    # SN
    dl=(1+zh)[:,None]*interp(chi,zs)
    mu=5*np.log10(dl)+25
    r=solve_triangular(L,mb[:,None]-mu,lower=True)
    chi2s=(r*r).sum(0)-(u@r)**2/uu
    return dict(cmb=chi2c,bao=chi2b,sn=chi2s,rd=rd,rs=rs,h=H[-1]*C)
def H_w0wa(lna,h,omc,ob=0.02236,w0=-1,wa=0,ok=0.0):
    a=np.exp(lna); om=omc+ob; ode=h**2-om-OMR-ok
    rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))
    return np.sqrt(om*a**-3+OMR*a**-4+ok*a**-2+rde)/C
