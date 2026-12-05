import sys
from darkclock.paths import res as rpath
import numpy as np, json, time
from darkclock import likelihood as like
from darkclock.sorkin import sim_smoothed
from darkclock.constants import C, OMR
delta=float(sys.argv[1]); alpha=float(sys.argv[2]); NS=int(sys.argv[3]); CH=2000; N=4000; ob=0.02236
ref=json.load(open(rpath('ref.json'))); L0=ref['lcdm']['chi2']
omcs=[0.116,0.120,0.124]
allc=[]; best=(1e99,None); stats=[]; nok=0
for c in range(NS//CH):
    xi=np.random.default_rng(5000+c).standard_normal((N,CH))
    for omc in omcs:
        lna,H,ok=sim_smoothed(alpha,omc,ob,nseed=CH,N=N,xi=xi,delta=delta)
        a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
        OL=1-rho[:,None]/H**2
        iz=[np.argmin(abs(lna+np.log1p(z))) for z in [0,1,1100]]
        if omc==0.120: stats.append(OL[iz][:,ok])
        chi=np.full(CH,np.inf); idx=np.where(ok)[0]
        if len(idx):
            o=like.observables(lna,H[:,idx],ob,omc+ob); t=o['cmb']+o['bao']+o['sn']
            t=np.where(np.isfinite(t),t,np.inf); chi[idx]=t
            k=np.argmin(t)
            if t[k]<best[0]: best=(float(t[k]),dict(omc=omc,chunk=c,seed=int(idx[k]),h=float(o['h'][k]),cmb=float(o['cmb'][k]),bao=float(o['bao'][k]),sn=float(o['sn'][k]),OL=[float(x) for x in OL[iz,idx[k]]]))
        nok+=ok.sum(); allc.append(chi)
allc=np.concatenate(allc); st=np.concatenate(stats,axis=1)
out=dict(delta=delta,alpha=alpha,NS=NS,okfrac=float(nok/allc.size),best=best,
  n_below_lcdm=int((allc<L0).sum()),n_within10=int((allc<L0+10).sum()),n_within100=int((allc<L0+100).sum()),ntot=int(allc.size),
  OL_rms={'0':float(np.sqrt((st[0]**2).mean())),'1':float(np.sqrt((st[1]**2).mean())),'1100':float(np.sqrt((st[2]**2).mean()))},
  frac_OL0_06_08=float(((st[0]>0.6)&(st[0]<0.8)).mean()))
json.dump(out,open(rpath('smooth_%g_%g.json'%(delta,alpha)),'w'),indent=1)
print(json.dumps(out))
