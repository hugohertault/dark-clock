"""Croissance linéaire sous-horizon avec puits mimétique : D = δρ_sombre·a³ n'est PAS réduit quand le fond perd Δω.
dD/dx = -E Θ/H ; dΘ/dx = -2Θ - 1.5 (D+D_b) a^-3/(C² H) ; E = ε a³ = ω_c + Δω(S - S'/3).
Baryons couplés aux photons avant z=1060 (D_b=0), puis tombent dans les puits. Mode k ≫ k_eq, normalisation primordiale identique."""
import sys; sys.path.insert(0,'/tmp/ev')
import numpy as np, json
from model import C, OMR
from scipy.integrate import solve_ivp
ob=0.02236
def run(h,omc,dw,zc,s):
    xc=-np.log1p(zc)
    S=lambda x:0.5*(1-np.tanh((x-xc)/s)); Sp=lambda x:-0.5*(1-np.tanh((x-xc)/s)**2)/s
    lam=h**2-ob-omc-OMR-dw*S(0.)
    H=lambda x:np.sqrt(ob*np.exp(-3*x)+OMR*np.exp(-4*x)+(omc+dw*S(x))*np.exp(-3*x)+lam)/C
    E=lambda x:omc+dw*(S(x)-Sp(x)/3)
    xd=-np.log(1061.)
    def f(x,y):
        D,Th,Db,Thb=y; Hx=H(x); src=1.5*(D+Db)*np.exp(-3*x)/(C**2*Hx)
        dD=-E(x)*Th/Hx; dTh=-2*Th-src
        if x<xd: return [dD,dTh,0,0]
        return [dD,dTh,-ob*Thb/Hx,-2*Thb-src]
    xi=np.log(1e-6); E0=E(xi)
    y0=[E0*1.0,-H(xi)*0.15,0,0]   # δ=1, dδ/dx=0.15 (croissance log de Meszaros)
    sol=solve_ivp(f,[xi,0],y0,rtol=1e-9,atol=1e-14,method='LSODA')
    D,Th,Db,Thb=sol.y[:,-1]
    return (D+Db)/(omc+ob+dw*S(0.))   # δ_m aujourd'hui
ref=run(0.6832,0.11972,0,5000,0.3)
out={}
for name,p in {'LCDM_bestfit':(0.6832,0.11972,0,5000,0.3),
               'LCDM_omc0.141_h0.733':(0.733,0.1414,0,5000,0.3),
               'puits_zc5000_bestfit':(0.7326,0.1414,0.1443,5000,0.3),
               'puits_zc2000_bestfit':(0.7326,0.1414,0.0409,2000,0.3),
               'puits_zc5000_dw0.03_omc0.12':(0.70,0.12,0.03,5000,0.3),
               'puits_zc10000_bestfit':(0.7022,0.1268,0.15,10000,0.3)}.items():
    r=run(*p)/ref; out[name]=dict(params=p,delta_ratio=r,P_ratio=r**2)
    print('%-30s δ_m/δ_ΛCDM = %.3f  (P ×%.2f)'%(name,r,r*r))
json.dump(out,open('/tmp/ev/growth_well.json','w'),indent=1)
