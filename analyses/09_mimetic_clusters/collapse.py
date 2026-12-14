"""Effondrement sphérique dans le fond mimétique avec injection de poussière.
Unités code : ρ_code = 8πG ρ/3 (1/Mpc^2), m = ρ_code r^3 (Mpc).
  r'' = -(m_old + m_inj)/(2 r^2) + V r - ρ_r r
  dm_inj/dt = -dV/dt * r^3     (injection uniforme par volume propre, dε/dt + θε = -dV/dt)
Fonds comparés :
  lcdm, w0wa      ΛCDM et CPL non couplé (énergie noire lisse, poussière conservée) ;
  mim             reconstruction mimétique du CPL ajusté (même H(z) que w0wa) ;
  cos             potentiel cosinus ajusté ;
  cos_jumeau      jumeau non couplé du cosinus : même H(z), poussière conservée ω_c a⁻³ et composante lisse
                  ρ_DE = ε + V - ρ_c, p_DE = -V (pour la reconstruction, ce jumeau est exactement le CPL).
Conditions initiales à a_i (mode croissant de l'ère de matière) : la coquille contient la masse de fond
augmentée de δ_i, r_i = a_i, v_i = H_i r_i (1 - δ_i/3). Le contraste initial de densité est donc δ_i, et
dans Einstein-de Sitter le seuil linéaire extrapolé δ_i a_c/a_i tend vers 1,686 quand a_i -> 0 (contrôle eds).
La masse d'un amas est la masse totale dans la coquille à l'effondrement, m_old + m_inj."""

from darkclock.paths import res as rpath
import numpy as np, json
from darkclock import likelihood as like
from darkclock.mimetic import H_mimetic
from darkclock.constants import C, OMR
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
lna=np.linspace(np.log(1e-8),0,6000); a=np.exp(lna); ob=0.02236; H0R=0.68/C; T0R=1/H0R
ref=json.load(open(rpath('ref.json'))); h,omc,w0,wa=ref['w0wa']['x']
xc=json.load(open(rpath('recon_mimetic.json')))['cos']['x']
def cosmic_time(H): return np.concatenate([[0],np.cumsum(0.5*(1/H[1:]+1/H[:-1])*(lna[1]-lna[0]))])+1/(2*H[0])
def background(kind):
    if kind=='eds':                       # poussière seule, pour le contrôle du seuil 1,686
        H=np.sqrt(0.3/C**2*a**-3); t=2/(3*H)
        return dict(t=t,a=a,H=H,rho=0.3/C**2*a**-3,rr=np.zeros_like(a),dV=np.zeros_like(a),Vacc=np.zeros_like(a))
    rb=ob/C**2*a**-3; rr=OMR/C**2*a**-4
    if kind in ('mim','cos','cos_jumeau'):
        if kind=='mim':
            Hw=like.H_w0wa(lna,h,omc,ob,w0,wa); w=w0+wa*(1-a); ode=h**2-omc-ob-OMR
            rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a))/C**2; V=-w*rde; t=cosmic_time(Hw); dV=np.gradient(V,t)
            oc=omc; vfun=lambda tt:(np.interp(tt,t,V),np.interp(tt,t,dV))
        else:
            oc=xc[0]; vfun=lambda tt:(xc[1]*H0R**2*(1+np.cos(tt/(xc[2]*T0R)+xc[3])),-xc[1]*H0R**2*np.sin(tt/(xc[2]*T0R)+xc[3])/(xc[2]*T0R))
        H,E,Vv,T=H_mimetic(lna,oc,vfun,ob)
        if kind=='cos_jumeau':            # même H(z), poussière conservée, composante lisse (ρ_DE, p_DE = -V)
            rc=oc/C**2*a**-3; rde=E+Vv-rc
            return dict(t=T,a=a,H=H,rho=rc+rb,rr=rr,dV=np.zeros_like(a),Vacc=-0.5*(rde-3*Vv))
        return dict(t=T,a=a,H=H,rho=E+rb,rr=rr,dV=np.gradient(Vv,T),Vacc=Vv)   # p = -V : terme d'accélération +V r
    # énergie noire non couplée w(a) : accélération -(1/2)(ρ_DE + 3 p_DE) r = -(1/2) ρ_DE (1+3w) r
    hh,oc,ww0,wwa=(ref['lcdm']['x']+[-1,0]) if kind=='lcdm' else (h,omc,w0,wa)
    H=like.H_w0wa(lna,hh,oc,ob,ww0,wwa); w=ww0+wwa*(1-a); ode=hh**2-oc-ob-OMR
    rde=ode*a**(-3*(1+ww0+wwa))*np.exp(-3*wwa*(1-a))/C**2
    return dict(t=cosmic_time(H),a=a,H=H,rho=oc/C**2*a**-3+rb,rr=rr,dV=np.zeros_like(a),Vacc=-0.5*rde*(1+3*w))
def shell(bg,delta_i,ai=1e-2,tend=None):
    t=bg['t']; x=np.log(ai); ti=np.exp(np.interp(x,lna,np.log(t))); Hi=np.exp(np.interp(x,lna,np.log(bg['H'])))   # interpolation log-log
    m_old=np.exp(np.interp(x,lna,np.log(bg['rho'])))*(1+delta_i)*ai**3     # masse de fond + excès δ_i
    r0=ai; v0=Hi*r0*(1-delta_i/3)
    Vacc=lambda tt:np.interp(tt,t,bg['Vacc']); dV=lambda tt:np.interp(tt,t,bg['dV']); rrf=lambda tt:np.interp(tt,t,bg['rr'])
    def rhs(tt,y):
        r,v,mi=y
        return [v,-(m_old+mi)/(2*r**2)+Vacc(tt)*r-rrf(tt)*r,-dV(tt)*r**3]
    ev=lambda tt,y:y[0]-1e-3*r0; ev.terminal=True
    sol=solve_ivp(rhs,[ti,t[-1] if tend is None else tend],[r0,v0,0.0],events=ev,rtol=1e-8,atol=1e-14,max_step=(t[-1]-ti)/2000,dense_output=True)
    r=sol.y[0]; ita=np.argmax(r); tta=sol.t[ita]; collapsed=sol.status==1
    return dict(collapsed=collapsed,t_c=sol.t[-1],t_ta=tta,mi_ta=sol.y[2][ita]/m_old,mi_c=sol.y[2][-1]/m_old,m_old=m_old,r_ta=r[ita])
def threshold(bg,zc,ai=1e-2):
    tc=np.interp(-np.log1p(zc),lna,bg['t'])
    f=lambda d: (lambda s:(s['t_c'] if s['collapsed'] else 2*bg['t'][-1]))(shell(bg,d,ai))-tc
    d=brentq(f,1e-5,0.08,xtol=1e-10); return d,shell(bg,d,ai)
if __name__=='__main__':
    res={}
    # contrôle : Einstein-de Sitter, seuil linéaire extrapolé à l'effondrement (attendu 1,686 quand a_i -> 0)
    bg=background('eds'); res['eds']={}
    for ai in [1e-2,1e-3,1e-4]:
        d,_=threshold(bg,0.0,ai); res['eds'][str(ai)]=d/ai
        print('EdS a_i=%g : δ_c extrapolé = δ_i/a_i = %.4f'%(ai,d/ai),flush=True)
    for kind in ['lcdm','w0wa','mim','cos_jumeau','cos']:
        bg=background(kind); res[kind]={}
        for zc in [1.0,0.5,0.3,0.0]:
            d,s=threshold(bg,zc)
            res[kind][zc]=dict(delta_i=d,inj_ta=s['mi_ta'],inj_c=s['mi_c'])
            print(kind,'z_coll',zc,'δ_i(a=0.01)=%.6f'%d,'masse injectée / masse ancienne : au retournement %.4f, à l effondrement %.4f'%(s['mi_ta'],s['mi_c']),flush=True)
    json.dump(res,open(rpath('collapse.json'),'w'),indent=1)
