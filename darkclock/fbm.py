"""Bruit fractionnaire exact en V via la transformée de Lamperti.
B_H(V) = V^H Y(ln V), Y gaussien stationnaire en u = ln V, Var Y = 1,
Cov[Y(u),Y(u+s)] = cosh(H s) - (2 sinh(|s|/2))^(2H) / 2.
H = 1/2 : Y = Ornstein-Uhlenbeck (Cov = e^{-|s|/2}) -> Sorkin standard."""
import numpy as np
U0, U1, DU = -110.0, 40.0, 0.01
def lamperti_cov(s, H):
    s = np.abs(s)
    with np.errstate(divide='ignore'):
        t = -np.expm1(2*H*np.log1p(-np.exp(-s)))   # 1-(1-e^-s)^2H, stable
    t = np.where(s == 0, 1.0, t)
    return 0.5*np.exp(H*s)*t + 0.5*np.exp(-H*s)
def sample_Y(H, nseed, rng):
    M = int((U1-U0)/DU)+1; L = 1 << int(np.ceil(np.log2(2*M)))
    s = np.arange(L//2+1)*DU; c = lamperti_cov(s, H)
    row = np.concatenate([c, c[-2:0:-1]])           # plongement circulant, taille L
    lam = np.fft.rfft(row).real if False else np.fft.fft(row).real
    neg = lam.min()/lam.max()
    lam = np.clip(lam, 0, None)
    out = np.empty((M, nseed))
    for k in range(nseed):
        z = rng.standard_normal(L) + 1j*rng.standard_normal(L)
        y = np.fft.fft(np.sqrt(lam/L)*z)
        out[:, k] = y.real[:M]
    return out, neg
