import sys
"""Énergie du champ positive dans le bruit de Sorkin.
Modèle (1) : Λ = α |S| / V  (S marche aléatoire en V : Λ > 0, ⟨Λ⟩ = α sqrt(2/π)/sqrt(V) ∝ 1/sqrt(N)).
Modèle (1q) : énergie quadratique Λ = α ℓ_P^2 S^2/V^{3/2}... -> voir rapport : 1/N, 10^-122 trop petit (pas simulé).
Modèle (2) : S relaxe avec un taux κ H(t) (temps de relaxation ~1/H) : dS = -κ H S dt + dW(V)."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.constants import C, OMR
from darkclock.sorkin import _vol_step
alpha=float(sys.argv[1]); kappa=float(sys.argv[2]); NS=int(sys.argv[3]); CH=2000; N=4000; ob=0.02236
ref=json.load(open(rpath('ref.json'))); L0=ref['lcdm']['chi2']
def sim(omc,xi):
    ns=xi.shape[1]; lna=np.linspace(np.log(1e-8),0,N); a=np.exp(lna); d=lna[1]-lna[0]
    rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
    H=np.zeros((N,ns)); st=tuple(np.zeros(ns) for _ in range(5)); V=np.zeros(ns); S=np.zeros(ns); L=np.zeros(ns)
    for i in range(N):
        on=lna[i]>lna[0]+4
        Hi=np.sqrt(rho[i]+(L/3 if on else 0.)); H[i]=Hi; dt=d/Hi
        st,Vn=_vol_step(st,a[i],dt); Vn=np.maximum(Vn,V); dV=Vn-V; V=Vn
        x=kappa*Hi*dt; fac=np.where(x>1e-8,(1-np.exp(-2*x))/(2*np.maximum(x,1e-300)),1.0)
        S=S*np.exp(-x)+xi[i]*np.sqrt(dV*fac)
        L=np.where(V>0,alpha*np.abs(S)/np.where(V>0,V,1),0.)
    return lna,H
allc=[]; best=(1e99,None); OLs=[]
for c in range(NS//CH):
    xi=np.random.default_rng(3000+c).standard_normal((N,CH))
    for omc in [0.116,0.120,0.124]:
        lna,H=sim(omc,xi); a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
        OL=1-rho[:,None]/H**2; iz=[np.argmin(abs(lna+np.log1p(z))) for z in [0,1,1100,1e5]]
        if omc==0.120: OLs.append(OL[iz])
        o=like.observables(lna,H,ob,omc+ob); t=o['cmb']+o['bao']+o['sn']; t=np.where(np.isfinite(t),t,np.inf)
        k=np.argmin(t)
        if t[k]<best[0]: best=(float(t[k]),dict(omc=omc,h=float(o['h'][k]),cmb=float(o['cmb'][k]),bao=float(o['bao'][k]),sn=float(o['sn'][k]),OL=[float(v) for v in OL[iz,k]]))
        allc.append(t)
allc=np.concatenate(allc); st=np.concatenate(OLs,axis=1)
out=dict(alpha=alpha,kappa=kappa,ntot=int(allc.size),best=best,dchi2_best=best[0]-L0,n_within100=int((allc<L0+100).sum()),
  OL_median={z:float(np.median(st[i])) for i,z in enumerate(['0','1','1100','1e5'])},
  OL_p16_p84_z0=[float(np.percentile(st[0],16)),float(np.percentile(st[0],84))])
json.dump(out,open(rpath('abs_%g_%g.json'%(alpha,kappa)),'w'),indent=1)
print(json.dumps(out))
