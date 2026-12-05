import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'recon_mimetic.py')).read().split('# 1) reconstruction')[0])
from scipy.optimize import minimize
def f(x,wmin):
    if not (0.05<x[0]<0.2) or x[3]<wmin: return 1e10
    vm=lambda tt:(x[1]*H0R**2*np.exp(-0.5*((tt/T0R-x[2])/x[3])**2)+x[4]*H0R**2, -x[1]*H0R**2*np.exp(-0.5*((tt/T0R-x[2])/x[3])**2)*(tt/T0R-x[2])/x[3]**2/T0R)
    H=H_mimetic(lna,x[0],vm,ob)[0]
    if not np.all(np.isfinite(H)): return 1e10
    o=like.observables(lna,H[:,None],ob,x[0]+ob); return float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
for wmin in [0.05,0.1,0.2]:
    best=None
    for x0 in [[0.12,0.2,0.5,max(wmin,0.15),0.6],[0.12,0.15,0.4,wmin*1.5,0.6],[0.12,-0.2,0.6,wmin*2,0.75]]:
        r=minimize(lambda x:f(x,wmin),x0,method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-4,maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    print('largeur >= %.2f/H0 : x'%wmin,np.round(best.x,4),'chi2',round(best.fun,2),'Δ',round(best.fun-1422.03,2),flush=True)
