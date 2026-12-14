"""Λ quantique (prior) + sélection d'observateurs comptés en temps propre φ (horloge sombre).
Univers de référence : h=0.6766, Ω_m=0.31, σ8=0.81, n_s=0.965. On varie ρ_Λ = s ρ_Λ,obs à
ρ_m a³ et spectre primordial fixés (la poussière mimétique = CDM, croissance standard).
Domaine : s = ρ_Λ/ρ_Λ,obs de 10^-2.5 à 10^2.5, prior plat en ρ_Λ > 0 (les valeurs négatives ne sont pas
échantillonnées) ; temps propre intégré de 0.05 à 300 Gyr. Le cas noté « éternel » est une fenêtre
d'observation de 1000 Gyr sans délai, donc tronquée à 300 Gyr par la grille : c'est un cas limite
numérique, pas une intégrale jusqu'à l'infini. Les résultats sont des quantiles de la loi a posteriori."""
from darkclock.paths import res as rpath
import numpy as np, json
from scipy.integrate import quad, solve_ivp
from scipy.special import erfc
h=0.6766; Om=0.31; OL=0.69; ob=0.049; s8=0.81; ns=0.965
H0=h*100/977.8   # 1/Gyr (100 km/s/Mpc = 1/9.778 Gyr)
# ---------- σ(M) à z=0 (Eisenstein-Hu sans oscillations)
def T_EH(k):  # k en h/Mpc
    om=Om*h*h; fb=ob/Om; theta=2.7255/2.7
    s=44.5*np.log(9.83/om)/np.sqrt(1+10*(ob*h*h)**0.75)
    ag=1-0.328*np.log(431*om)*fb+0.38*np.log(22.3*om)*fb**2
    ke=k*h; G=Om*h*(ag+(1-ag)/(1+(0.43*ke*s)**4))
    q=k*theta**2/G; L=np.log(2*np.e+1.8*q); C=14.2+731/(1+62.5*q)
    return L/(L+C*q*q)
def sig(R):
    f=lambda lk: (np.exp(lk))**(3+ns)*T_EH(np.exp(lk))**2*(3*(np.sin(np.exp(lk)*R)-np.exp(lk)*R*np.cos(np.exp(lk)*R))/(np.exp(lk)*R)**3)**2
    return np.sqrt(quad(f,np.log(1e-4),np.log(1e3),limit=400)[0])
norm=s8/sig(8.0)
rhom=2.775e11*Om    # h² Msun/Mpc³ -> M en Msun/h
def sigM(M): return norm*sig((3*M/(4*np.pi*rhom))**(1/3))
# ---------- croissance et temps pour un s donné
def history(s):
    # ln a de 1e-3 à loin ; H² = H0²(Om a^-3 + s OL)
    lna=np.linspace(np.log(1e-3),np.log(1e3) if s>0 else 0,40000)
    a=np.exp(lna); E2=Om*a**-3+s*OL; H=H0*np.sqrt(E2)
    Omz=Om*a**-3/E2
    def rhs(x,y):
        aa=np.exp(x); e2=Om*aa**-3+s*OL; om=Om*aa**-3/e2
        dlnH=-1.5*om
        return [y[1],-(2+dlnH)*y[1]+1.5*om*y[0]]
    sol=solve_ivp(rhs,(lna[0],lna[-1]),[a[0],a[0]],t_eval=lna,rtol=1e-8,atol=1e-12)
    D=sol.y[0]
    t=np.concatenate([[0],np.cumsum(0.5*(1/H[1:]+1/H[:-1])*np.diff(lna))])+ 2/(3*H[0])
    OLz=s*OL/E2
    return t,D,OLz
t0,D0,_=history(1.0)
Dnow=np.interp(13.8,t0,D0)   # normalisation : D(t=13.8 Gyr) de notre univers
def run(Mth=1e12,delay=5.0,tau=10.0,dc=1.686):
    sg0=sigM(Mth)
    ss=np.logspace(-2.5,2.5,300)
    w_s=[]; obsOL=[]; wts=[]
    tgrid=np.linspace(0.05,300,6000)
    for s in ss:
        t,D,OLz=history(s)
        Dg=np.interp(tgrid,t,D); OLg=np.interp(tgrid,t,OLz)
        F=erfc(dc/(np.sqrt(2)*sg0*Dg/Dnow))
        dF=np.gradient(F,tgrid)
        # taux d'observation par unité de temps propre φ : ∫ dF(t_f) 1[delay < t-t_f < delay+tau]
        cum=np.concatenate([[0],np.cumsum(0.5*(dF[1:]+dF[:-1])*np.diff(tgrid))])
        Fat=lambda tt: np.interp(tt,tgrid,cum,left=0,right=cum[-1])
        rate=Fat(tgrid-delay)-Fat(tgrid-delay-tau)
        tot=np.trapezoid(rate,tgrid)
        w_s.append(tot*s)          # prior plat en ρ_Λ : dP ∝ ds = s dln s
        obsOL.append(OLg); wts.append(rate*s)
    w_s=np.array(w_s); lns=np.log(ss)
    Ws=w_s/np.trapezoid(w_s,lns)
    cdf=np.concatenate([[0],np.cumsum(0.5*(Ws[1:]+Ws[:-1])*np.diff(lns))])
    P_s_lt1=np.interp(0,lns,cdf)
    smed=np.exp(np.interp(0.5,cdf,lns))
    # distribution de Ω_Λ observé (mesure : prior × taux en φ)
    OLall=np.concatenate(obsOL); W=np.concatenate([wi*np.gradient(lns)[i] for i,wi in enumerate(wts)])
    o=np.argsort(OLall); c=np.cumsum(W[o]); c/=c[-1]
    P_OL_lt=np.interp(0.69,OLall[o],c)
    OLmed=np.interp(0.5,c,OLall[o])
    OL16,OL84=np.interp([0.16,0.84],c,OLall[o])
    return dict(Mth=Mth,delay=delay,tau=tau,sigma_gal0=sg0,P_s_lt_1=P_s_lt1,s_median=smed,
                P_OmL_obs_lt_069=P_OL_lt,OmL_median=OLmed,OmL_16_84=[OL16,OL84])
out=[]
for Mth in [1e11,1e12]:
    for delay,tau in [(5,10),(3,10),(5,5),(0,1e3)]:
        r=run(Mth,delay,tau); out.append(r)
        print(f"M>{Mth:.0e}  délai {delay} Gyr, fenêtre {tau} Gyr : σ_gal(z=0)={r['sigma_gal0']:.2f} | P(ρΛ<obs)={r['P_s_lt_1']:.3f}, s_med={r['s_median']:.1f} | Ω_Λ observé médian={r['OmL_median']:.2f} [{r['OmL_16_84'][0]:.2f},{r['OmL_16_84'][1]:.2f}], P(Ω_Λ<0.69)={r['P_OmL_obs_lt_069']:.2f}")
json.dump(out,open(rpath('observateurs.json'),'w'),indent=1)
