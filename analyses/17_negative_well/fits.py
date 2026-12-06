import sys, json, numpy as np
sys.path.insert(0,'/tmp/fit')
from multiprocessing import Pool
from scipy.optimize import minimize
P0=np.array([1.04190,0.02237,0.1200,3.044,0.9649,0.0544]); ST=np.array([3e-4,1.5e-4,1.2e-3,0.014,0.004,0.007])
def job(spec):
    import classlike as CL
    name,mim,sh0es,free=spec
    if free:   # omega_mim libre (7e paramètre)
        f=lambda q: CL.chi2(q[:6],mim=(q[6],mim[1],mim[2]),sh0es=sh0es) if q[6]>=0 else 1e10
        x0=np.append(P0,mim[0]); st=np.append(ST,0.003)
    else:
        f=lambda q: CL.chi2(q,mim=mim,sh0es=sh0es); x0=P0.copy(); st=ST
    sim=np.vstack([x0]+[x0+np.eye(len(x0))[i]*st[i] for i in range(len(x0))])
    r=minimize(f,x0,method='Nelder-Mead',options=dict(initial_simplex=sim,fatol=0.05,xatol=1e-6,maxfev=1100,adaptive=True))
    q=r.x; mm=(q[6],mim[1],mim[2]) if free else mim
    d=CL.chi2(q[:6],mim=mm,sh0es=sh0es,ret=True); d={k:float(v) for k,v in d.items()}
    d.update(name=name,params=list(map(float,q)),mim=list(map(float,mm)) if mm else None,sh0es=sh0es,nfev=r.nfev)
    print(json.dumps(d),flush=True); return d
if __name__=='__main__':
    specs=[('LCDM',None,False,False),('LCDM+SH0ES',None,True,False)]
    for om in [0.002,0.005,0.01,0.02]: specs.append((f'puits_zc5000_om{om}',(om,5000,0.3),False,False))
    specs.append(('puits_zc5000_libre+SH0ES',(0.01,5000,0.3),True,True))
    specs.append(('puits_zc2000_libre+SH0ES',(0.01,2000,0.3),True,True))
    for om in [-0.003,-0.006]: specs.append((f'bosse_zc20000_om{om}',(om,20000,0.3),False,False))
    with Pool(4) as p: res=p.map(job,specs)
    json.dump(res,open('/tmp/fit/fits.json','w'),indent=1)
