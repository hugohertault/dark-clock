import sys
"""Λ(t) = A * 3 H_ref^2 * (V/V_ref)^(H-1) * Y(ln V)  : bruit fractionnaire de Hurst H en V (S = V^H Y, Λ = α S/V).
H=1/2 : Sorkin (modèle 1), α = A*3*H_ref^2*sqrt(V_ref) ≈ 1.09 A."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock import fbm
from darkclock.constants import C, OMR
from darkclock.sorkin import _vol_step
Hh=float(sys.argv[1]); A=float(sys.argv[2]); NS=int(sys.argv[3]); CH=1000; N=4000; ob=0.02236
VREF=5.0e13; HREF=0.68/C
ref=json.load(open(rpath('ref.json'))); L0=ref['lcdm']['chi2']
def sim(omc, Y):
    ns=Y.shape[1]; lna=np.linspace(np.log(1e-8),0,N); a=np.exp(lna); d=lna[1]-lna[0]
    rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
    H=np.zeros((N,ns)); ok=np.ones(ns,bool); st=tuple(np.zeros(ns) for _ in range(5)); L=np.zeros(ns); cols=np.arange(ns)
    for i in range(N):
        on = lna[i] > lna[0]+4
        H2=rho[i]+(L/3 if on else 0.); bad=H2<=0; ok&=~bad
        Hi=np.sqrt(np.where(bad,rho[i],H2)); H[i]=Hi
        st,V=_vol_step(st,a[i],d/Hi)
        u=np.log(np.maximum(V,1e-300)); x=np.clip((u-fbm.U0)/fbm.DU,0,Y.shape[0]-1.001); j=x.astype(int); w=x-j
        y=Y[j,cols]*(1-w)+Y[j+1,cols]*w
        L=np.where(V>0, A*3*HREF**2*(np.maximum(V,1e-300)/VREF)**(Hh-1)*y, 0.)
    return lna,H,ok
allc=[]; best=(1e99,None); good=[]; OLs=[]
for c in range(NS//CH):
    Y,_=fbm.sample_Y(Hh,CH,np.random.default_rng(9000+c))
    for omc in [0.116,0.120,0.124]:
        lna,H,ok=sim(omc,Y); a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
        OL=1-rho[:,None]/H**2; iz=[np.argmin(abs(lna+np.log1p(z))) for z in [0,0.5,1,2,1100]]
        if omc==0.120: OLs.append(OL[iz][:,ok])
        chi=np.full(CH,np.inf); idx=np.where(ok)[0]
        if len(idx):
            o=like.observables(lna,H[:,idx],ob,omc+ob); t=o['cmb']+o['bao']+o['sn']; t=np.where(np.isfinite(t),t,np.inf); chi[idx]=t
            for k in np.where(t<L0+10)[0]:
                good.append(dict(chi2=float(t[k]),omc=omc,chunk=c,seed=int(idx[k]),h=float(o['h'][k]),cmb=float(o['cmb'][k]),bao=float(o['bao'][k]),sn=float(o['sn'][k]),OL=[float(v) for v in OL[iz,idx[k]]]))
            k=np.argmin(t)
            if t[k]<best[0]: best=(float(t[k]),dict(omc=omc,chunk=c,seed=int(idx[k]),h=float(o['h'][k]),cmb=float(o['cmb'][k]),bao=float(o['bao'][k]),sn=float(o['sn'][k]),OL=[float(v) for v in OL[iz,idx[k]]]))
        allc.append(chi)
allc=np.concatenate(allc); st=np.concatenate(OLs,axis=1)
out=dict(H=Hh,A=A,NS=NS,ntot=int(allc.size),okfrac=float(np.isfinite(allc).mean()),best=best,
  n_below_lcdm=int((allc<L0).sum()),n_below_w0wa=int((allc<ref['w0wa']['chi2']).sum()),n_within4=int((allc<L0+4).sum()),n_within10=int((allc<L0+10).sum()),n_within100=int((allc<L0+100).sum()),
  OL_rms={z:float(np.sqrt((st[i]**2).mean())) for i,z in enumerate(['0','0.5','1','2','1100'])},
  good=sorted(good,key=lambda g:g['chi2'])[:20])
json.dump(out,open(rpath('fbm_%g_%g.json'%(Hh,A)),'w'),indent=1)
print(json.dumps({k:v for k,v in out.items() if k!='good'}))
