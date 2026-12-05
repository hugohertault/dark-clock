"""Contrôles rapides partie (2) : univers sans composante de type poussière ; limite de Jeans du mimétique ; a0 de Verlinde."""
import numpy as np
from darkclock import likelihood as like
from scipy.optimize import minimize_scalar
lna=np.linspace(np.log(1e-8),0,6000); ob=0.02236
def tot(h,omc):
    H=like.H_w0wa(lna,h,omc,ob); o=like.observables(lna,H[:,None],ob,omc+ob)
    return float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
r=minimize_scalar(lambda h:tot(h,0.0),bounds=(0.3,0.95),method='bounded')
print('baryons + Lambda seulement : h=%.3f chi2=%.0f (LCDM 1422)'%(r.x,r.fun))
for k in [1,10]:
    cs=(1/2997.92458)/k; print('croissance jusqu a k=%g h/Mpc : c_s < %.1e c, gamma < %.1e'%(k,cs,2*cs**2/(1+3*cs**2)))
c=2.998e8; H0=67.7e3/3.0857e22; print('a0 Verlinde cH0/6 = %.2e m/s^2 (RAR : 1.20e-10)'%(c*H0/6))
