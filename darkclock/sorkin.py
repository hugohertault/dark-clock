"""Λ « toujours présent » de Sorkin et ses variantes (projet The dark clock, §5 de l'article).

Unités : Mpc, c = 1. H² = ρ + Λ/3 avec ρ = (ω_m a⁻³ + ω_r a⁻⁴)/C² (8πG/3 absorbé).
V est le 4-volume du passé causal de l'observateur comobile, calculé par récurrence exacte
(_vol_step) : V(t) = (4π/3) ∫ a(t')³ [χ(t) − χ(t')]³ dt'.

- sim_sorkin      : modèle 1 d'Ahmed, Dodelson, Greene, Sorkin (2004), Λ = α S/V, S marche aléatoire en V
- H_powerV        : Λ déterministe = K V^{-p} (champ moyen, p = 1/2 pour Sorkin)
- H_diffusion     : unimodulaire + non-conservation (Josset, Perez, Sudarsky 2017)
- sim_smoothed    : Sorkin lissé par une mémoire causale de largeur δ en ln V
"""
import numpy as np
from .constants import C, OMR


def _vol_step(state, a, dt):
    chi, M0, M1, M2, M3 = state
    w = a**3*dt
    chi = chi + dt/a
    M0 = M0 + w; M1 = M1 + w*chi; M2 = M2 + w*chi**2; M3 = M3 + w*chi**3
    V = 4*np.pi/3*(chi**3*M0 - 3*chi**2*M1 + 3*chi*M2 - M3)
    return (chi, M0, M1, M2, M3), V

def H_powerV(lna, omc, K, p, ob=0.02236):
    """Λ déterministe = K * V^-p, V = 4-volume du passé causal de l'observateur comobile.
    p=1/2 : champ moyen de Sorkin, K = alpha (sans dimension). K,p peuvent être vecteurs (calcul vectorisé).
    Retourne H (N, n) en 1/Mpc et V (N,n)."""
    K = np.atleast_1d(np.asarray(K, float)); p = np.atleast_1d(np.asarray(p, float))
    n = max(len(K), len(p)); K = np.broadcast_to(K, (n,)); p = np.broadcast_to(p, (n,))
    a = np.exp(lna); d = lna[1]-lna[0]
    rho = ((omc+ob)*a**-3 + OMR*a**-4)/C**2
    H = np.zeros((len(lna), n)); Vs = np.zeros((len(lna), n))
    st = tuple(np.zeros(n) for _ in range(5)); V = np.zeros(n); L = np.zeros(n)
    for i in range(len(lna)):
        Hi = np.sqrt(np.maximum(rho[i] + L/3, 1e-300)); H[i] = Hi
        st, V = _vol_step(st, a[i], d/Hi); Vs[i] = V
        L = np.where(V > 0, K*np.where(V > 0, V, 1.)**(-p), 0.)
    return H, Vs

def H_diffusion(lna, h, omc, xi, ob=0.02236, astart=1/1101.):
    """Gravité unimodulaire avec non-conservation (Josset-Perez-Sudarsky 2017) :
    Λ_eff(t) = Λ_* + 8piG ∫ J,  J = xi * rho_c  (taux constant, énergie MN -> Λ si xi>0).
    La partie accumulée avant astart est une constante absorbée dans Λ_* (voir rapport).
    xi en unités de H0_ref = 100 km/s/Mpc * h. Λ_* ajusté par tir pour H(z=0)=h."""
    from scipy.optimize import brentq
    a = np.exp(lna); d = lna[1]-lna[0]
    H0 = h/C
    def run(Ls, full=False):
        rc = omc/C**2*a**-3; rb = ob/C**2*a**-3; rr = OMR/C**2*a**-4
        H = np.zeros(len(lna)); rcv = rc[0]; rL = Ls
        for i in range(len(lna)):
            Hi = np.sqrt(max(rcv + rb[i] + rr[i] + rL, 1e-300)); H[i] = Hi
            if a[i] >= astart:
                # RK2 en ln a sur rho_c et rho_L
                def f(rc_, rL_):
                    Hh = np.sqrt(max(rc_ + rb[i] + rr[i] + rL_, 1e-300))  # rb,rr au pas i (erreur O(d))
                    q = xi*H0*rc_/Hh
                    return -3*rc_ - q, q
                k1 = f(rcv, rL); k2 = f(rcv + d*k1[0], rL + d*k1[1])
                rcv = rcv + d*(k1[0]+k2[0])/2*np.exp(0)  # rho_c complet
                rL = rL + d*(k1[1]+k2[1])/2
            else:
                rcv = rcv*np.exp(-3*d)
        if full: return H
        return H[-1]-H0 if np.isfinite(H[-1]) and np.all(np.isfinite(H)) and H.min()>1e-200 else -H0
    W = 2e4*abs(xi)
    Ls = brentq(run, (0.2-W)*H0**2, (4+W)*H0**2, xtol=1e-13*H0**2, maxiter=300)
    return run(Ls, True), Ls

def sim_smoothed(alpha, omc, ob=0.02236, nseed=1000, N=6000, lna0=np.log(1e-8), xi=None, seed=0,
                 delta=1.0, zon=None):
    """Sorkin (modèle 1 d'Ahmed et al.) dont Λ est lissé par une moyenne exponentielle en ln V
    de largeur delta (mémoire de l'émergence : noyau causal K(lnV-lnV') = exp(-(lnV-lnV')/delta)/delta).
    delta=0 -> Sorkin standard."""
    rng = np.random.default_rng(seed)
    if xi is None: xi = rng.standard_normal((N, nseed))
    a = np.exp(lna := np.linspace(lna0, 0, N)); d = lna[1]-lna[0]
    rho = ((omc+ob)*a**-3 + OMR*a**-4)/C**2
    H = np.zeros((N, nseed)); ok = np.ones(nseed, bool)
    st = tuple(np.zeros(nseed) for _ in range(5)); V = np.zeros(nseed)
    S = np.zeros(nseed); Lraw = np.zeros(nseed); Ls = np.zeros(nseed)
    for i in range(N):
        on = (lna[i] > lna0+4) and (zon is None or lna[i] > -np.log1p(zon))
        H2 = rho[i] + (Ls/3 if on else 0.)
        bad = H2 <= 0; ok &= ~bad
        Hi = np.sqrt(np.where(bad, rho[i], H2)); H[i] = Hi
        st, Vn = _vol_step(st, a[i], d/Hi); Vn = np.maximum(Vn, V)
        dV = Vn-V
        S = S + xi[i]*np.sqrt(dV)
        dlnV = np.where(V > 0, np.log(np.where(V > 0, Vn, 1)/np.where(V > 0, V, 1)), 0.)
        V = Vn
        Lraw = np.where(V > 0, alpha*S/np.where(V > 0, V, 1), 0.)
        if delta > 0:
            w = 1-np.exp(-dlnV/delta)
            Ls = Ls + w*(Lraw-Ls)
        else:
            Ls = Lraw
    return lna, H, ok


def sim_sorkin(alpha, omc, omb=0.02236, nseed=1000, N=6000, lna0=np.log(1e-8), seed=0, xi=None, zon=None):
    """Everpresent Lambda: Lambda = alpha*S/V, S brownian in V (past-cone 4-volume). Units Mpc, c=1.
       returns lna grid, H [1/Mpc] array (N, nseed), ok mask"""
    rng=np.random.default_rng(seed)
    if xi is None: xi=rng.standard_normal((N,nseed))
    lna=np.linspace(lna0,0,N); d=lna[1]-lna[0]
    a=np.exp(lna); om=omc+omb
    rho=(om*a**-3+OMR*a**-4)/C**2
    H=np.zeros((N,nseed)); ok=np.ones(nseed,bool)
    chi=np.zeros(nseed); M=[np.zeros(nseed) for _ in range(4)]
    S=np.zeros(nseed); V=np.zeros(nseed); Lam=np.zeros(nseed)
    for i in range(N):
        on=(lna[i]>lna0+4) and (zon is None or lna[i]>-np.log1p(zon))
        H2=rho[i]+(Lam/3 if on else 0.)
        bad=H2<=0; ok&=~bad
        Hi=np.sqrt(np.where(bad,rho[i],H2)); H[i]=Hi
        dt=d/Hi; w=a[i]**3*dt
        chi=chi+dt/a[i]
        M[0]+=w; M[1]+=w*chi; M[2]+=w*chi**2; M[3]+=w*chi**3
        Vn=4*np.pi/3*(chi**3*M[0]-3*chi**2*M[1]+3*chi*M[2]-M[3])
        Vn=np.maximum(Vn,V)
        S=S+xi[i]*np.sqrt(Vn-V); V=Vn
        Lam=np.where(V>0,alpha*S/np.where(V>0,V,1),0.)
    return lna,H,ok
