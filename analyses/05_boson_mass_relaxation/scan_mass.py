import sys
"""Boson sombre = porteur du nombre d'éléments ; ses fluctuations relaxent avec une masse m(t).
dS = -m(t) S dt + dW(V)  (Ornstein-Uhlenbeck en temps propre, bruit de Sorkin en V),  Λ = α S / V.
m(t) = mu * H0ref * (rho_m(a)/rho_m0)^q :  q=0 masse fixe ; q=3/4 caméléon n=1 (m^2 ∝ rho^{3/2}) ;
q=(n+2)/(2(n+1)) caméléon général ; q=1/2 -> m ∝ H en ère de matière (sans échelle)."""
from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as like
from darkboson.constants import C, OMR
from darkboson.sorkin import _vol_step
q=float(sys.argv[1]); mu=float(sys.argv[2]); alpha=float(sys.argv[3]); NS=int(sys.argv[4]); CH=2000; N=4000; ob=0.02236
H0R=0.68/C
ref=json.load(open(rpath('ref.json'))); L0=ref['lcdm']['chi2']
def sim(omc, xi):
    ns=xi.shape[1]; lna=np.linspace(np.log(1e-8),0,N); a=np.exp(lna); d=lna[1]-lna[0]
    rho=((omc+ob)*a**-3+OMR*a**-4)/C**2; mass=mu*H0R*a**(-3*q)
    H=np.zeros((N,ns)); ok=np.ones(ns,bool); st=tuple(np.zeros(ns) for _ in range(5)); V=np.zeros(ns); S=np.zeros(ns); L=np.zeros(ns)
    for i in range(N):
        on = lna[i] > lna[0]+4
        H2=rho[i]+(L/3 if on else 0.); bad=H2<=0; ok&=~bad
        Hi=np.sqrt(np.where(bad,rho[i],H2)); H[i]=Hi; dt=d/Hi
        st,Vn=_vol_step(st,a[i],dt); Vn=np.maximum(Vn,V); dV=Vn-V; V=Vn
        x=mass[i]*dt; dec=np.exp(-x)
        # OU exact sur le pas : variance injectée dV*(1-e^{-2x})/(2x)
        fac=np.where(x>1e-8,(1-np.exp(-2*x))/(2*np.maximum(x,1e-300)),1.0)
        S=S*dec+xi[i]*np.sqrt(dV*fac)
        L=np.where(V>0,alpha*S/np.where(V>0,V,1),0.)
    return lna,H,ok
allc=[]; best=(1e99,None); good=[]; OLs=[]
for c in range(NS//CH):
    xi=np.random.default_rng(7000+c).standard_normal((N,CH))
    for omc in [0.116,0.120,0.124]:
        lna,H,ok=sim(omc,xi); a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
        OL=1-rho[:,None]/H**2; iz=[np.argmin(abs(lna+np.log1p(z))) for z in [0,0.5,1,2,1100]]
        if omc==0.120: OLs.append(OL[iz][:,ok])
        chi=np.full(CH,np.inf); idx=np.where(ok)[0]
        if len(idx):
            o=like.observables(lna,H[:,idx],ob,omc+ob); t=o['cmb']+o['bao']+o['sn']; t=np.where(np.isfinite(t),t,np.inf); chi[idx]=t
            for k in np.where(t<L0+10)[0]:
                good.append(dict(chi2=float(t[k]),omc=omc,chunk=c,seed=int(idx[k]),h=float(o['h'][k]),OL=[float(v) for v in OL[iz,idx[k]]]))
            k=np.argmin(t)
            if t[k]<best[0]: best=(float(t[k]),dict(omc=omc,chunk=c,seed=int(idx[k]),h=float(o['h'][k]),cmb=float(o['cmb'][k]),bao=float(o['bao'][k]),sn=float(o['sn'][k]),OL=[float(v) for v in OL[iz,idx[k]]]))
        allc.append(chi)
allc=np.concatenate(allc); st=np.concatenate(OLs,axis=1) if OLs else np.zeros((5,0))
med=lambda x: float(np.median(np.abs(x))) if x.size else None
out=dict(q=q,mu=mu,alpha=alpha,NS=NS,ntot=int(allc.size),okfrac=float(np.isfinite(allc).mean()),best=best,
  n_below_lcdm=int((allc<L0).sum()),n_within4=int((allc<L0+4).sum()),n_within10=int((allc<L0+10).sum()),n_within100=int((allc<L0+100).sum()),
  OL_med_abs={z:med(st[i]) for i,z in enumerate(['0','0.5','1','2','1100'])},
  frac_OL0_06_08=float(((st[0]>0.6)&(st[0]<0.8)).mean()) if st.size else None,
  good=sorted(good,key=lambda g:g['chi2'])[:20])
json.dump(out,open(rpath('mass_%g_%g_%g.json'%(q,mu,alpha)),'w'),indent=1)
print(json.dumps({k:v for k,v in out.items() if k!='good'}))
