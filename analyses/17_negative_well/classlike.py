"""Vraisemblance complète : CLASS (patch MIM) + Planck 2018 plik-lite TTTEEE + 2 bins TT bas-ℓ + prior τ
+ DESI DR2 BAO + Pantheon+ (M marginalisé) [+ SH0ES]."""
import sys, os, subprocess, tempfile, re, numpy as np
sys.path.insert(0,'/tmp/planck-lite-py')
from planck_lite_py import PlanckLitePy
from scipy.linalg import cholesky, solve_triangular
import pandas as pd
CLASS='/tmp/class_public/class'
PL=PlanckLitePy(data_directory='/tmp/planck-lite-py/data',year=2018,spectra='TTTEEE',use_low_ell_bins=True)
D='/tmp/dl/'
bz=[];bv=[];bq=[]
for l in open(D+'desi_gaussian_bao_ALL_GCcomb_mean.txt'):
    if l.startswith('#'): continue
    z,v,q=l.split(); bz.append(float(z)); bv.append(float(v)); bq.append(q)
bz=np.array(bz); bv=np.array(bv); bq=np.array(bq); bicov=np.linalg.inv(np.loadtxt(D+'desi_gaussian_bao_ALL_GCcomb_cov.txt'))
sn=pd.read_csv(D+'pp.dat',sep=r'\s+'); n=len(sn); cov=np.fromfile(D+'pp.cov',sep=' '); cov=cov[1:].reshape(n,n)
m=(sn.zHD.values>0.01); zs=sn.zHD.values[m]; zh=sn.zHEL.values[m]; mb=sn.m_b_corr.values[m]
Lc=cholesky(cov[np.ix_(m,m)],lower=True); u=solve_triangular(Lc,np.ones(m.sum()),lower=True); uu=u@u
T0=2.7255e6
BASE="""omega_b = {ob}
omega_cdm = {oc}
100*theta_s = {th}
ln10^{{10}}A_s = {las}
n_s = {ns}
tau_reio = {tau}
N_ur = 2.0328
N_ncdm = 1
m_ncdm = 0.06
output = tCl,pCl,lCl,mPk
lensing = yes
l_max_scalars = 2600
P_k_max_h/Mpc = 1
write_background = yes
background_verbose = 1
thermodynamics_verbose = 1
fourier_verbose = 1
root = {root}
"""
MIM="""Omega_fld = 1e-12
fluid_equation_of_state = MIM
omega_mim = {om}
zc_mim = {zc}
s_mim = {s}
cs2_fld = 0
use_ppf = no
"""
def run_class(p, mim=None):
    with tempfile.TemporaryDirectory(dir='/tmp/fit') as td:
        root=td+'/r_'
        ini=BASE.format(ob=p[1],oc=p[2],th=p[0],las=p[3],ns=p[4],tau=p[5],root=root)
        if mim is not None and mim[0]!=0: ini+=MIM.format(om=mim[0],zc=mim[1],s=mim[2])
        open(td+'/x.ini','w').write(ini)
        r=subprocess.run([CLASS,td+'/x.ini'],capture_output=True,text=True,timeout=300)
        log=r.stdout+r.stderr
        if 'rror' in log or r.returncode!=0: return None
        cl=np.loadtxt(root+'00_cl_lensed.dat'); bg=np.loadtxt(root+'00_background.dat')
    rd=float(re.findall(r'baryon drag stops.*?sound horizon rs = ([\d.]+)',log,re.S)[0])
    s8=float(re.findall(r'sigma8=([\d.]+) for baryons\+cdm',log)[0])
    return cl,bg,rd,s8
def chi2(p, mim=None, sh0es=False, ret=False):
    out=run_class(p,mim)
    if out is None: return 1e10
    cl,bg,rd,s8=out
    ell=cl[:,0]; f=T0**2
    # CLASS lensed cl columns: l TT EE TE BB phiphi ...
    tt=cl[:,1]*f; ee=cl[:,2]*f; te=cl[:,3]*f
    c_cmb=-2*PL.loglike(tt,te,ee,2)
    c_tau=((p[5]-0.0544)/0.0073)**2
    z=bg[::-1,0]; H=bg[::-1,3]; chi=bg[::-1,4]; h=H[0]*299792.458/100
    DM=np.interp(bz,z,chi); DH=1/np.interp(bz,z,H); DV=(bz*DM**2*DH)**(1/3)
    th=np.where(bq=='DM_over_rs',DM,np.where(bq=='DH_over_rs',DH,DV))/rd
    db=th-bv; c_bao=db@bicov@db
    dl=(1+zh)*np.interp(zs,z,chi); r=solve_triangular(Lc,mb-5*np.log10(dl)-25,lower=True)
    c_sn=(r*r).sum()-(u@r)**2/uu
    c=c_cmb+c_tau+c_bao+c_sn
    if sh0es: c+=((100*h-73.04)/1.04)**2
    if ret: return dict(chi2=c,cmb=c_cmb,tau=c_tau,bao=c_bao,sn=c_sn,H0=100*h,sigma8=s8,S8=s8*np.sqrt((p[1]+p[2]+0.000645)/h**2/0.3),rd=rd)
    return c if np.isfinite(c) else 1e10
if __name__=='__main__':
    p0=[1.04190,0.02237,0.1200,3.044,0.9649,0.0544]
    import time; t=time.time(); print(chi2(p0,ret=True), time.time()-t)
    print(chi2(p0,mim=(0.03,5000,0.3),ret=True))
