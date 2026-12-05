"""Effondrement sphérique dans le fond mimétique avec injection de poussière.
Unités code : ρ_code = 8πG ρ/3 (1/Mpc^2), m = ρ_code r^3 (Mpc).
  r'' = -(m_old + m_inj)/(2 r^2) + V r - ρ_r r
  dm_inj/dt = -dV/dt * r^3     (injection uniforme par volume propre, dε/dt + θε = -dV/dt)
Le fond (a, V(t), ρ_r) est pris dans le modèle mimétique-DESI reconstruit (ou ΛCDM, w0wa pour contrôle)."""
from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C, OMR
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236
ref=json.load(open(rpath('ref.json'))); h,omc,w0,wa=ref['w0wa']['x']
def background(kind):
    if kind=='mim':
        Hw=like.H_w0wa(lna,h,omc,ob,w0,wa); w=w0+wa*(1-a); ode=h**2-omc-ob-OMR
        rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))/C**2; V=-w*rde
        t=np.concatenate([[0],np.cumsum(0.5*(1/Hw[1:]+1/Hw[:-1])*(lna[1]-lna[0]))])+1/(2*Hw[0])
        dV=np.gradient(V,t); H,E,Vv,T=H_mimetic(lna,omc,lambda tt:(np.interp(tt,t,V),np.interp(tt,t,dV)),ob)
        return dict(t=T,a=a,H=H,eps=E,V=Vv,dV=np.gradient(Vv,T),Vacc=Vv)   # p=-V : terme d'accélération +V r
    # w0wa avec énergie noire non couplée, fluide w(a): accélération -(1/2)(ρ_DE+3p_DE) r = -(1/2)ρ_DE(1+3w) r
    hh,oc,ww0,wwa=(ref['lcdm']['x']+[-1,0]) if kind=='lcdm' else (h,omc,w0,wa)
    H=like.H_w0wa(lna,hh,oc,ob,ww0,wwa); w=ww0+wwa*(1-a); ode=hh**2-oc-ob-OMR
    rde=ode*a**(-3*(1+ww0+wwa))*np.exp(-3*wwa*(1-a))/C**2
    t=np.concatenate([[0],np.cumsum(0.5*(1/H[1:]+1/H[:-1])*(lna[1]-lna[0]))])+1/(2*H[0])
    return dict(t=t,a=a,H=H,eps=oc/C**2*a**-3,V=rde,dV=np.zeros_like(a),Vacc=-0.5*rde*(1+3*w))
def shell(bg,delta_i,ai=1e-2,tend=None):
    t=bg['t']; i0=np.searchsorted(bg['a'],ai); ti=t[i0]; Hi=bg['H'][i0]
    rb=ob/C**2*bg['a']**-3; rr=OMR/C**2*bg['a']**-4
    m_old=(bg['eps'][i0]+rb[i0])*(1+delta_i)*ai**3     # x=1 comobile
    r0=ai*(1-delta_i/3); v0=Hi*r0*(1-delta_i/3)
    Vacc=lambda tt:np.interp(tt,t,bg['Vacc']); dV=lambda tt:np.interp(tt,t,bg['dV']); rrf=lambda tt:np.interp(tt,t,rr)
    def rhs(tt,y):
        r,v,mi=y
        return [v,-(m_old+mi)/(2*r**2)+Vacc(tt)*r-rrf(tt)*r,-dV(tt)*r**3]
    ev=lambda tt,y:y[0]-1e-3*r0; ev.terminal=True
    sol=solve_ivp(rhs,[ti,t[-1] if tend is None else tend],[r0,v0,0.0],events=ev,rtol=1e-8,atol=1e-14,max_step=(t[-1]-ti)/2000,dense_output=True)
    r=sol.y[0]; ita=np.argmax(r); tta=sol.t[ita]; collapsed=sol.status==1
    return dict(collapsed=collapsed,t_c=sol.t[-1],t_ta=tta,mi_ta=sol.y[2][ita]/m_old,mi_c=sol.y[2][-1]/m_old,m_old=m_old,r_ta=r[ita])
res={}
for kind in ['lcdm','w0wa','mim']:
    bg=background(kind); res[kind]={}
    for zc in [1.0,0.5,0.3,0.0]:
        tc=np.interp(-np.log1p(zc),lna,bg['t'])
        f=lambda d: (lambda s:(s['t_c'] if s['collapsed'] else 2*bg['t'][-1]))(shell(bg,d))-tc
        d=brentq(f,1e-4,0.05,xtol=1e-9); s=shell(bg,d)
        res[kind][zc]=dict(delta_i=d,inj_ta=s['mi_ta'],inj_c=s['mi_c'])
        print(kind,'z_coll',zc,'δ_i(a=0.01)=%.6f'%d,'masse injectée / masse ancienne : au retournement %.4f, à l effondrement %.4f'%(s['mi_ta'],s['mi_c']),flush=True)
json.dump(res,open(rpath('collapse.json'),'w'),indent=1)
