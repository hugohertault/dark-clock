"""Attracteur de Damour-Polyakov / Damour-Nordtvedt : scalaire χ (en unités de M_P) couplé à la trace de la matière,
A(χ) = exp(κ χ^2/2) ; équation (repère d'Einstein, N = ln a, 3 - χ'^2 ≈ 3) :
  χ'' + (3/2)(1 - w_tot) χ' + 3 (ρ_m/ρ_tot)... plus précisément  (2/3)χ'' + (1-w)χ' = -(1-3w) κ χ
avec w = p_tot/ρ_tot (le rayonnement ne source pas : 1-3w ne compte que matière et Λ (1-3w = 4 pour Λ !)).
On suit sépérément matière et Λ :  (1-3w)ρ_tot = ρ_m + 4ρ_Λ.
Couplage non universel à l'électron : δ ln m_e = ξ χ (linéaire) => δ(z) ∝ χ(z). On demande δ(1100) = 0.008."""
from darkboson.paths import res as rpath
import numpy as np, json
from scipy.integrate import solve_ivp
Om,Or=0.304,9.0e-5; OL=1-Om-Or
def rhs(N,y,k):
    x,v=y; a=np.exp(N); rm=Om*a**-3; rr=Or*a**-4; rl=OL; rt=rm+rr+rl
    w=(rr/3-rl)/rt; src=(rm+4*rl)/rt
    return [v,1.5*(-(1-w)*v-src*k*x)]
res={}
for k in [0.1,1,3,10,30,100]:
    s=solve_ivp(rhs,[np.log(1e-6),0],[1.0,0.0],args=(k,),rtol=1e-10,atol=1e-14,dense_output=True,max_step=0.01)
    x=lambda z: s.sol(-np.log1p(z))[0]; v=lambda z: s.sol(-np.log1p(z))[1]
    d_rec=x(1100); r089=abs(x(0.89)/d_rec); r0=abs(x(0)/d_rec)
    # dérive aujourd'hui : d ln m_e/dt = ξ χ' H0 ; avec δ(1100)=0.008
    H0yr=1/14.38e9; drift=abs(v(0)/d_rec)*0.008*H0yr
    # enveloppe (max |χ| sur z<1)
    zz=np.linspace(0,1,200); env=max(abs(x(z)) for z in zz)/abs(d_rec)
    res[k]=dict(ratio_z089=r089,ratio_z0=r0,env_z_lt1=env,derive_par_an=drift)
    print('κ=%5g  δ(0.89)/δ(1100)=%.2e  δ(0)/δ(1100)=%.2e  max_{z<1}=%.2e  => δ(0.89)=%.1e (borne 1.6e-7*)  dérive=%.1e /an (borne 1.1e-16)'%(k,r089,r0,env,0.008*r089,drift))
json.dump(res,open(rpath('dp_attractor.json'),'w'),indent=1)
print('(*) Bagdonaite et al. 2014 : Δμ/μ = (-1.0 ± 1.3)e-7 ; on prend |Δμ/μ| < ~3e-7 à 2σ, δm_e/m_e ≈ Δμ/μ')
