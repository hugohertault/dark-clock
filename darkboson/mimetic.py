"""Gravité mimétique avec potentiel (Chamseddine-Mukhanov-Vikman 2014).
S = ∫√-g [ R/2 + λ(g^{μν}∂φ∂φ + 1) - V(φ) ] + S_m ; contrainte => φ = t (temps cosmique).
Fluide mimétique : ρ = ε + V, p = -V, avec  dε/dt + 3Hε = -dV/dt  (ε = partie poussière, ∝ λ).
Unités : Mpc, c=1 ; densités en unités de H^2 (8πG/3 absorbé) : H^2 = ρ_b+ρ_r + ε + V/3·3 ... on note v = V en unités H^2 (même convention que ρ)."""
import numpy as np
from .constants import C, OMR
def H_mimetic(lna, omc, vfun, ob=0.02236):
    """vfun(t) -> v(t) en unités de H^2 [1/Mpc^2] et dv/dt. Retourne H (N,), eps, v, t."""
    a=np.exp(lna); d=lna[1]-lna[0]
    rb=ob/C**2*a**-3; rr=OMR/C**2*a**-4
    y=omc/C**2            # y = eps*a^3 ; dy/dt = -a^3 dV/dt  (exact pour V constant)
    t=1/(2*np.sqrt(rr[0]+rb[0]+y*a[0]**-3))   # ère de radiation
    N=len(lna); H=np.zeros(N); E=np.zeros(N); Vv=np.zeros(N); T=np.zeros(N)
    for i in range(N):
        v,dv=vfun(t); eps=y*a[i]**-3
        H2=rb[i]+rr[i]+eps+v
        if not np.isfinite(H2) or H2<=0: H[i:]=np.nan; break
        Hi=np.sqrt(H2); H[i]=Hi; E[i]=eps; Vv[i]=v; T[i]=t
        if i==N-1: break
        dt1=d/Hi; k1y=-a[i]**3*dv*dt1
        t2=t+dt1; v2,dv2=vfun(t2); y2=y+k1y
        H2p=rb[i+1]+rr[i+1]+y2*a[i+1]**-3+v2
        if H2p<=0 or not np.isfinite(H2p): H[i+1:]=np.nan; break
        dt2=d/np.sqrt(H2p); k2y=-a[i+1]**3*dv2*dt2
        y=y+(k1y+k2y)/2; t=t+(dt1+dt2)/2
    return H,E,Vv,T
