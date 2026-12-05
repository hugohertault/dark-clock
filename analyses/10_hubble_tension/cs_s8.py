"""C. Terme γ(□φ)² : vitesse du son de la poussière mimétique c_s^2 = γ/(2-3γ) (Chamseddine-Mukhanov-Vikman 2014, éq. 82).
Croissance dépendant de k (fond ΛCDM) :
 dδc/dN=-Θc ; dδb/dN=-Θb ; dΘc/dN=-(2+dlnH/dN)Θc-1.5(ε δc+ρb δb)/H^2+(c_s k/(aH))^2 δc ; dΘb/dN=-(2+dlnH/dN)Θb-1.5(ε δc+ρb δb)/H^2
σ8 = intégrale du spectre Eisenstein-Hu × suppression^2 ; suppression de P(k) aux échelles Lyman-α (k = 1-5 h/Mpc, z = 3)."""
from darkboson.paths import res as rpath
import numpy as np, json
from darkboson import likelihood as like
from darkboson.constants import C, OMR
from scipy.integrate import quad
ref=json.load(open(rpath('ref.json'))); h,omc=ref['lcdm']['x']; ob=0.02236
lna=np.linspace(np.log(1e-2),0,3000); a=np.exp(lna); dN=lna[1]-lna[0]
H=like.H_w0wa(lna,h,omc,ob); eps=omc/C**2*a**-3; rb=ob/C**2*a**-3; dlnH=np.gradient(np.log(H),lna)
def growth(k_hMpc,cs):
    k=k_hMpc*h  # 1/Mpc
    y=np.array([1.,1.,-1.,-1.])*a[0]; out=np.zeros((len(a),))
    def f(i,y):
        dc,db,Tc,Tb=y; src=1.5*(eps[i]*dc+rb[i]*db)/H[i]**2
        return np.array([-Tc,-Tb,-(2+dlnH[i])*Tc-src+(cs*k/(a[i]*H[i]))**2*dc,-(2+dlnH[i])*Tb-src])
    for i in range(len(a)):
        out[i]=(eps[i]*y[0]+rb[i]*y[1])/(eps[i]+rb[i])
        if i<len(a)-1: k1=f(i,y); k2=f(i+1,y+dN*k1); y=y+dN*(k1+k2)/2
    return out
Om=(omc+ob)/h**2; fb=ob/(omc+ob)
def T_EH(k):
    om=Om*h**2; s=44.5*np.log(9.83/om)/np.sqrt(1+10*(ob)**0.75)
    al=1-0.328*np.log(431*om)*fb+0.38*np.log(22.3*om)*fb**2
    G=Om*h*(al+(1-al)/(1+(0.43*k*h*s)**4)); q=k*(2.7255/2.7)**2/G
    L=np.log(2*np.e+1.8*q); Cc=14.2+731/(1+62.5*q); return L/(L+Cc*q*q)
ks=np.geomspace(1e-3,50,90)
iz3=np.argmin(abs(lna+np.log(4.0)))
res={}
for gam in [0,1e-10,1e-9,1e-8,3e-8,1e-7,3e-7,1e-6]:
    cs=np.sqrt(gam/(2-3*gam))
    R0=[];R3=[]
    g0=growth(1e-4,cs)
    for k in ks:
        g=growth(k,cs); R0.append(g[-1]/g0[-1]); R3.append(g[iz3]/g0[iz3])
    R0=np.array(R0); R3=np.array(R3)
    def s8(R):
        f=lambda lk:(lambda k:k**(3+0.965)*T_EH(k)**2*np.interp(np.log(k),np.log(ks),R)**2*(3*(np.sin(8*k)-8*k*np.cos(8*k))/(8*k)**3)**2)(np.exp(lk))
        return quad(f,np.log(1e-3),np.log(50),limit=400)[0]
    if gam==0: base=s8(R0)
    r=np.sqrt(s8(R0)/base)
    sup=lambda k,R: float(np.interp(np.log(k),np.log(ks),R)**2)
    res[gam]=dict(c_s=float(cs),sigma8_ratio=float(r),S8=float(0.817*r),P_supp_z3={str(k):sup(k,R3) for k in [0.5,1,3,5,10]})
    print('γ=%.0e c_s=%.1e  σ8/σ8_ΛCDM=%.4f  S8=%.3f  P/P_ΛCDM à z=3 : k=1:%.3f k=3:%.3f k=5:%.3f k=10:%.3f'%(gam,cs,r,0.817*r,sup(1,R3),sup(3,R3),sup(5,R3),sup(10,R3)),flush=True)
json.dump(res,open(rpath('cs_s8.json'),'w'),indent=1)
