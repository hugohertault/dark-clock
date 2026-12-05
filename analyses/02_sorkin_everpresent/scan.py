import sys
from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as like
from darkboson.sorkin import sim_sorkin
from darkboson.constants import C, OMR
from scipy.special import logsumexp
alpha=float(sys.argv[1]); NS=int(sys.argv[2]); ZON=float(sys.argv[3]) if len(sys.argv)>3 else None; CH=2000; N=6000; ob=0.02236
omcs=np.round(np.arange(0.110,0.1301,0.002),3)
ref=json.load(open(rpath('ref.json')))
out=dict(zon=ZON,alpha=alpha,NS=NS,omcs=list(omcs),best=None)
allchi=[]; nok=0; best=(1e99,None); good=[]
for c in range(NS//CH):
    xi=np.random.default_rng(1000+c).standard_normal((N,CH))
    for omc in omcs:
        lna,H,ok=sim_sorkin(alpha,omc,ob,nseed=CH,N=N,xi=xi,zon=ZON)
        chi=np.full(CH,np.inf)
        idx=np.where(ok)[0]
        if len(idx):
            o=like.observables(lna,H[:,idx],ob,omc+ob)  # quick prefilter on cmb+bao via sn computed only for passing
            pre=o['cmb']+o['bao']
            chi[idx]=pre+1405.0+50*0  # placeholder (sn lower bound approx); refine below for candidates
            sel=idx[np.argsort(pre)[:20]]
            if len(sel):
                o2=like.observables(lna,H[:,sel],ob,omc+ob)
                tot=o2['cmb']+o2['bao']+o2['sn']; chi[sel]=tot
                for k,s in enumerate(sel):
                    if tot[k]<ref['lcdm']['chi2']+20:
                        a=np.exp(lna); rho=((omc+ob)*a**-3+OMR*a**-4)/C**2
                        OmL=1-rho/H[:,s]**2
                        zz=[0,0.5,1,2,1100]; iz=[np.argmin(abs(lna+np.log1p(z))) for z in zz]
                        good.append(dict(chunk=c,seed=int(s),omc=float(omc),chi2=float(tot[k]),cmb=float(o2['cmb'][k]),bao=float(o2['bao'][k]),sn=float(o2['sn'][k]),h=float(o2['h'][k]),OmL={str(z):float(OmL[i]) for z,i in zip(zz,iz)}))
                    if tot[k]<best[0]: best=(float(tot[k]),dict(chunk=c,seed=int(s),omc=float(omc)))
        nok+=ok.sum(); allchi.append(chi)
allchi=np.array(allchi)  # (chunks*omcs, CH)
# evidence relative: mean of exp(-chi2/2) over seeds & omc grid (prefiltered ones have chi2>=~1465 -> negligible)
lnZ=logsumexp(-allchi/2)-np.log(allchi.size)
out.update(okfrac=float(nok/allchi.size),best=best,lnZ=float(lnZ),
  n_below_lcdm=int((allchi<ref['lcdm']['chi2']).sum()), n_below_w0wa=int((allchi<ref['w0wa']['chi2']).sum()),
  n_within10=int((allchi<ref['lcdm']['chi2']+10).sum()), ntot=int(allchi.size), good=sorted(good,key=lambda g:g['chi2'])[:30])
json.dump(out,open(rpath('scan_%g_%s.json'%(alpha,ZON)),'w'),indent=1)
print(json.dumps({k:v for k,v in out.items() if k!='good'}))
for g in out['good'][:5]: print(g)
