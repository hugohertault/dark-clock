# Variation precoce de G : effet sur r_s et H0 infere (approx. echelle BAO/CMB)
import numpy as np
from scipy.integrate import quad
h=0.6766; wb=0.02242; wc=0.1193; wr=4.18e-5*1.0  # photons+neutrinos approx
zstar=1090.
def rs(Gfac):
    # avant recombinaison G_eff = Gfac*G0 -> H^2 multiplie par Gfac
    def integrand(a):
        H=100*np.sqrt(Gfac*((wb+wc)/a**3+wr/a**4))
        R=3*wb/(4*2.47e-5)*a
        cs=299792.458/np.sqrt(3*(1+R))
        return cs/(a*a*H)
    return quad(integrand,1e-8,1/(1+zstar))[0]
r0=rs(1.0)
print("Gfac  r_s/r_s0  H0 (theta_s fixe, approx H0 ∝ 1/r_s)")
for g in [1.0,1.02,1.04,1.06,1.10,1.16,1.18]:
    r=rs(g); print(f"{g:5.2f}  {r/r0:.4f}   {67.5*r0/r:.2f}")
# Gdot/G si G passe de Gfac a 1 entre z=1090 et z~0 sur ~13.8 Gyr (borne LLR = aujourd'hui)
for g in [1.04,1.16]:
    print(f"Gfac={g}: <Gdot/G> moyen ~ {-(np.log(g))/13.8e9:.2e} /an (LLR : (7.1±7.6)e-14/an AUJOURD'HUI)")
