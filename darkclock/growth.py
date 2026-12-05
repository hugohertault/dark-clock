"""Perturbations linéaires (sous-horizon) : fluide mimétique + baryons, jauge synchrone comobile avec la poussière mimétique.
Dans cette jauge δφ=0 (φ = temps propre) donc δV = 0 : l'énergie noire mimétique est homogène, la poussière a c_s = 0.
  ε' + θ ε = -V'(φ)   =>   dδc/dt = -δθ + Γ δc ,  Γ = (dV/dt)/ε
  baryons : dδb/dt = -δθ   (même écoulement géodésique après le découplage)
  Raychaudhuri perturbée : dδθ/dt + 2H δθ = -4πG (ε δc + ρb δb)
En N = ln a, Θ = δθ/H :  dδc/dN = -Θ + (Γ/H) δc ; dδb/dN = -Θ ;
  dΘ/dN = -(2 + dlnH/dN) Θ - (3/2)(ε δc + ρb δb)/H^2     (ρ en unités de H^2, 4πGρ = 3/2 ρ)
Modèle standard (CDM + énergie noire non couplée) : Γ = 0.
fσ8 mesuré par les RSD = divergence des vitesses : fσ8(z) = σ8,0 * (-Θ(z)) / δm(0)."""
import numpy as np
from .constants import C
def grow(lna, H, eps, rb, dVdt, ai=1e-2):
    """H, eps, rb, dVdt sur la grille lna (unités Mpc). Retourne dict avec D (δm normalisé à 1 aujourd'hui), fs (=-Θ/δm0), lna."""
    m = lna >= np.log(ai); x = lna[m]; Hh = H[m]; e = eps[m]; b = rb[m]; G = (dVdt[m]/e)/Hh
    dlnH = np.gradient(np.log(Hh), x); dN = x[1]-x[0]
    def f(i, y):
        dc, db, Th = y
        return np.array([-Th + G[i]*dc, -Th, -(2+dlnH[i])*Th - 1.5*(e[i]*dc + b[i]*db)/Hh[i]**2])
    y = np.array([ai, ai, -ai]); Y = np.zeros((len(x), 3)); Y[0] = y
    for i in range(len(x)-1):  # RK2 (coefficients interpolés au milieu)
        k1 = f(i, y); k2 = f(i+1, y + dN*k1); y = y + dN*(k1+k2)/2; Y[i+1] = y
    dm = (e*Y[:,0] + b*Y[:,1])/(e+b)
    return dict(lna=x, dm=dm, Theta=Y[:,2], dm0=dm[-1])
