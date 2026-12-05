from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from scipy.optimize import minimize
lna=np.linspace(np.log(1e-8),0,6000); ob=0.02236
def chi2(p,model):
    if model=='lcdm': h,omc=p; w0,wa=-1,0
    else: h,omc,w0,wa=p
    if w0+wa>=0: return 1e10
    H=like.H_w0wa(lna,h,omc,ob,w0,wa)
    if not np.all(np.isfinite(H)): return 1e10
    o=like.observables(lna,H[:,None],ob,omc+ob)
    return float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
def parts(p,model):
    if model=='lcdm': h,omc=p; w0,wa=-1,0
    else: h,omc,w0,wa=p
    o=like.observables(lna,like.H_w0wa(lna,h,omc,ob,w0,wa)[:,None],ob,omc+ob)
    return {k:float(o[k][0]) for k in ['cmb','bao','sn']}
res={}
r1=minimize(chi2,[0.675,0.119],args=('lcdm',),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=4000))
r2=minimize(chi2,[0.67,0.119,-0.8,-0.7],args=('w0wa',),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=20000))
r2=minimize(chi2,r2.x,args=('w0wa',),method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-5,maxiter=20000))
for nm,r,mod in [('lcdm',r1,'lcdm'),('w0wa',r2,'w0wa')]:
    res[nm]=dict(x=list(r.x),chi2=r.fun,parts=parts(r.x,mod)); print(nm,np.round(r.x,4),round(r.fun,2),parts(r.x,mod))
# Laplace evidence: numerical Hessian
def hess(f,x,eps):
    k=len(x); Hm=np.zeros((k,k)); f0=f(x)
    for i in range(k):
        for j in range(i,k):
            ei=np.zeros(k); ej=np.zeros(k); ei[i]=eps[i]; ej[j]=eps[j]
            Hm[i,j]=Hm[j,i]=(f(x+ei+ej)-f(x+ei-ej)-f(x-ei+ej)+f(x-ei-ej))/(4*eps[i]*eps[j])
    return Hm
for nm,mod,eps,vol in [('lcdm','lcdm',[1e-3,2e-4],0.30*0.02),('w0wa','w0wa',[1e-3,2e-4,1e-2,3e-2],0.30*0.02*2*5)]:
    x=np.array(res[nm]['x']); Hm=hess(lambda p:chi2(p,mod),x,eps)/2  # Hessian of -lnL
    cov=np.linalg.inv(Hm); res[nm]['sig']=list(np.sqrt(np.diag(cov)))
    lnZ=-res[nm]['chi2']/2+len(x)/2*np.log(2*np.pi)+0.5*np.log(np.linalg.det(cov))-np.log(vol)
    res[nm]['lnZ']=lnZ; print(nm,'sig',np.round(res[nm]['sig'],4),'lnZ',round(lnZ,2))
json.dump(res,open(rpath('ref.json'),'w'),indent=1)
