from darkclock.paths import res as rpath
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import json
out = {}
Om, Orad = 0.315, 9.1e-5
OL = 1 - Om - Orad

# ---------- A) Coupled Ratra-Peebles chameleon WITHOUT Lambda (self-acceleration attempt)
def run_rp(M4n, beta, n=1, a0=1e-4, full=False):
    # units H0=1, Mp=1 ; rho_hat = 3 Om a^-3 (conserved), rho_m(E) = rho_hat*A
    V = lambda p: M4n*p**(-n)
    dV = lambda p: -n*M4n*p**(-n-1)
    N0 = np.log(a0)
    rh0 = 3*Om*a0**-3
    p0 = (n*M4n/(beta*rh0))**(1/(n+1))   # start at minimum
    def rhs(N, y):
        p, dp = y
        a = np.exp(N)
        rm = 3*Om*a**-3*np.exp(beta*p); rr = 3*Orad*a**-4
        H2 = (rm + rr + V(p))/(3 - dp**2/2)
        epsH = 0.5*(dp**2 + (rm + 4*rr/3)/H2)
        ddp = -(3 - epsH)*dp - (dV(p) + beta*rm)/H2
        return [dp, ddp]
    sol = solve_ivp(rhs, [N0, 0], [p0, 0.0], rtol=1e-9, atol=1e-12, method='LSODA', dense_output=True)
    p, dp = sol.y[:, -1]
    rm = 3*Om*np.exp(beta*p); H2 = (rm + 3*Orad + V(p))/(3 - dp**2/2)
    if not full:
        return H2
    return sol

def tune(beta, n=1):
    f = lambda lg: run_rp(10**lg, beta, n) - 1.0
    lg = brentq(f, -3, 3, xtol=1e-6)
    return 10**lg

res = []
for beta in [0.0, 0.1, 1/np.sqrt(6), 1.0]:
    b = max(beta, 1e-8)
    M4n = tune(b)
    sol = run_rp(M4n, b, full=True)
    Ns = np.linspace(np.log(1e-4), 0, 400)
    ps, dps = sol.sol(Ns)
    a = np.exp(Ns)
    rm = 3*Om*a**-3*np.exp(b*ps); rr = 3*Orad*a**-4; V = M4n/ps
    H2 = (rm + rr + V)/(3 - dps**2/2)
    K = 0.5*H2*dps**2
    w_phi = (K - V)/(K + V)
    Ophi = (K + V)/(3*H2)
    # w at z=0, 0.5, 1
    zs = 1/a - 1
    rec = dict(beta=beta, M4n=M4n, phi0=float(ps[-1]), w0=float(w_phi[-1]),
               w_z05=float(np.interp(0.5, zs[::-1], w_phi[::-1])),
               w_z1=float(np.interp(1.0, zs[::-1], w_phi[::-1])),
               Ophi0=float(Ophi[-1]),
               dA_over_A_since_z1=float(b*(ps[-1] - np.interp(1.0, zs[::-1], ps[::-1]))),
               m_over_H0=float(np.sqrt(2*M4n/ps[-1]**3)))
    # deceleration q0
    epsH = 0.5*(dps[-1]**2 + (rm[-1] + 4*rr[-1]/3)/H2[-1])
    rec['q0'] = float(epsH - 1)
    res.append(rec)
    if abs(beta - 1/np.sqrt(6)) < 1e-6:
        out['rp_curve'] = dict(z=[float(v) for v in zs[::20]], w=[float(v) for v in w_phi[::20]])
out['ratra_peebles_no_Lambda'] = res

# ---------- B) Chameleon with Lambda (f(R) Hu-Sawicki n=1 equivalent): w_DE(z)
# For HS n=1 at large curvature: f_R(a) = f_R0 * ((Om+4OL)/(Om a^-3 + 4OL))^2 ; scalar phi = -sqrt(3/2) ln(1+f_R) ~ -sqrt(3/2) f_R
# Effective DE in Jordan-frame to leading order (Hu & Sawicki 2007): w_eff + 1 ~ O(f_R0). We compute it directly:
# rho_DE/rho_L = 1 + delta with delta derived from f(R) Friedmann eq at linear order in f_R (designer approx)
def wde_hs(fR0, a):
    # Jordan-frame f(R) Friedmann (linear in f_R): H^2 = H_LCDM^2 + [ -f_R H^2 + (f - ... ) ] ; use known approx
    # Hu-Sawicki eq. (approx): w_eff(a) ~ -1 - fR(a) * (something O(1)); we evaluate numerically via the
    # quasi-static f(R) background: 3 H^2 (1+f_R) = rho + (f_R R - f)/2 - 3 H^2 * a d f_R/da
    # with f = -2 Lam + fR-correction: for HS n=1, f ~ -2Lam - f_R0 R0^2/R  =>  f_R = f_R0 R0^2/R^2
    R0 = 3*(Om + 4*OL)
    Lam = 3*OL
    Ns = np.log(a)
    def Rof(H2_unused, aa):
        return 3*(Om*aa**-3 + 4*OL)
    fR = lambda aa: fR0*(R0/Rof(0, aa))**2
    f = lambda aa: -2*Lam - fR0*R0**2/Rof(0, aa)   # f(R) correction term
    rho = Om*3*a**-3
    dfR = np.gradient(fR(a), Ns)
    H2 = (rho + (fR(a)*Rof(0, a) - f(a))/2)/(3*(1 + fR(a) + dfR))
    rhoDE = 3*H2 - rho
    w = -1 - np.gradient(np.log(rhoDE), Ns)/3
    return w
a = np.linspace(1/3, 1, 200)
hs = {}
for fR0 in [-1e-4, -1e-5, -1e-6]:
    w = wde_hs(fR0, a)
    hs[str(fR0)] = dict(w0=float(w[-1]), w_z1=float(np.interp(0.5, a, w)), max_dev=float(np.max(np.abs(w[5:-5] + 1))))
out['hu_sawicki_wDE'] = hs

# ---------- C) WKB check: oscillating field with density-dependent mass, matter era
def osc(p, ratio0, span):
    # a = t^{2/3}, H = 2/(3t), m = m0 * a^{-3p}
    t0 = 1.0
    m0 = ratio0*(2/(3*t0))
    def rhs(t, y):
        a = t**(2/3); m = m0*a**(-3*p)
        return [y[1], -2/t*y[1] - m**2*y[0]]
    ts = np.geomspace(t0, t0*span, 60)
    sol = solve_ivp(rhs, [t0, t0*span], [1.0, 0.0], rtol=1e-10, atol=1e-14, method='DOP853', dense_output=True)
    rhoa3 = []
    for T in ts:
        yv = sol.sol(T); a3 = T**2; m = m0*T**(-2*p)
        rhoa3.append((0.5*yv[1]**2 + 0.5*m**2*yv[0]**2)*a3)
    rhoa3 = np.array(rhoa3)
    # fit rho ∝ a^{-3(1+w)}  ->  rho a^3 ∝ a^{-3w},  a^3 = t^2
    lna3 = 2*np.log(ts)
    sl = np.polyfit(lna3[10:], np.log(rhoa3[10:]), 1)[0]
    return -sl   # = w_eff (since rho a^3 ∝ (a^3)^{-w})
wkb = []
for name, p, r0, span in [("masse constante (CDM)", 0.0, 200, 30),
                          ("symmetron (m ∝ ρ^1/2)", 0.5, 300, 30),
                          ("caméléon Ratra-Peebles n=1 (m ∝ ρ^3/4)", 0.75, 3000, 30),
                          ("f(R) Hu-Sawicki n=1 (m ∝ ρ^3/2)", 1.5, 3e4, 10)]:
    wkb.append(dict(model=name, p=p, w_num=float(osc(p, r0, span)), w_wkb=p))
out['wkb'] = wkb

# ---------- D) Compton wavelengths per environment, HS n=1, |f_R0|
c_over_H0 = 2997.9  # Mpc/h
env = [("vide cosmique (δ = -0.8)", 0.2), ("densité moyenne", 1.0), ("amas (200 ρ_c)", 200/Om),
       ("halo galactique à 8 kpc (~0.01 M☉/pc³ DM)", 0.01/(1.4e-7*0.7**2)/1.0/Om*0 + 0.01/(2.775e-7*0.7**2)/Om),
       ("voisinage solaire baryons+DM (~0.1 M☉/pc³)", 0.1/(2.775e-7*0.7**2)/Om),
       ("Terre (5.5 g/cm³)", 5.5/(1.878e-29*0.7**2)/Om)]
comp = []
for fR0 in [1e-6]:
    m0 = np.sqrt((Om + 4*OL)/(2*fR0))   # in H0
    for nm, d in env:
        x = (Om*d + 4*OL)/(Om + 4*OL)
        m = m0*x**1.5
        lam_Mpc = c_over_H0/0.7/m
        fR = fR0/x**2
        comp.append(dict(env=nm, rho_over_mean=d, lambda_C=lam_Mpc, fR=fR))
out['compton'] = comp

# ---------- E) Linear growth in f(R), G_eff/G = 1 + (1/3) k^2/(k^2 + a^2 m^2)
def growth(fR0, k):
    m0 = np.sqrt((Om + 4*OL)/(2*fR0)) / c_over_H0 if fR0 > 0 else np.inf  # h/Mpc
    def E2(a): return Om*a**-3 + OL
    def rhs(N, y):
        a = np.exp(N); d, dd = y
        dlnH = -1.5*Om*a**-3/E2(a)
        Oma = Om*a**-3/E2(a)
        if np.isfinite(m0):
            m = m0*((Om*a**-3 + 4*OL)/(Om + 4*OL))**1.5
            G = 1 + (1/3)*k**2/(k**2 + a**2*m**2)
        else:
            G = 1.0
        return [dd, -(2 + dlnH)*dd + 1.5*Oma*G*d]
    a_i = 1e-3
    sol = solve_ivp(rhs, [np.log(a_i), 0], [a_i, a_i], rtol=1e-9, atol=1e-14)
    d, dd = sol.y[:, -1]
    return d, dd/d
gr = []
D0, f0 = growth(0, 0.1)
for fR0 in [1e-4, 1e-5, 1e-6, 1e-7]:
    for k in [0.02, 0.1, 0.5]:
        D, f = growth(fR0, k)
        D0, f0 = growth(0, k)
        gr.append(dict(fR0=fR0, k=k, dD=float(D/D0 - 1), dfsig8=float(f*D/(f0*D0) - 1)))
out['growth'] = gr

# ---------- F) Fifth force vs DM needs
beta_fr = 1/np.sqrt(6)
out['fifth_force'] = dict(Geff_max_fR=1 + 2*beta_fr**2, v_boost_max=float(np.sqrt(1 + 2*beta_fr**2)))

json.dump(out, open(rpath('results.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
