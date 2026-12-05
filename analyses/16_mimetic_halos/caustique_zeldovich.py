"""Quand la poussière mimétique forme-t-elle ses premières caustiques dans un champ gaussien réaliste ?

Critère de Zel'dovich : un élément de fluide croise d'autres flux (et φ devient multivalué) quand
D(t)·λ₁ ≥ 1, où λ₁ est la plus grande valeur propre du tenseur de déformation linéaire ∂_i∂_jΨ
(normalisé à D = 1 aujourd'hui). La loi des valeurs propres est celle de Doroshkevich (1970).
La fraction de masse « multi-flux » vaut F = P(λ₁ > 1/σ_lin), σ_lin étant l'écart-type du
contraste linéaire NON lissé, fini seulement s'il existe une coupure aux petites échelles.

Coupures étudiées :
  * mimétique minimal (c_s = 0) : aucune coupure physique (pas de vitesse thermique, pas de libre
    parcours) ; on montre la dépendance en une coupure arbitraire k_max ;
  * terme γ(□φ)² : vitesse du son c_s² = γ/(2-3γ) ⇒ échelle de Jeans k_J = √(3/2 Ω_c) aH/c_s,
    qui GRANDIT en longueur comobile avec le temps (k_J ∝ a^(-1/2) en ère de matière).
Sorties : redshifts où 1 %, 10 %, 50 % de la matière noire est passée en régime multi-flux ;
masse de demi-mode M_hm(z) du terme γ (comparée à la borne des satellites + lentilles + Lyman-α).
"""
from darkboson.paths import res as rpath
import numpy as np, json
from scipy.integrate import quad, solve_ivp

h, Om, Ob, ns, s8 = 0.6766, 0.3111, 0.0490, 0.9665, 0.8102
Oc = Om - Ob; Or = 9.1e-5; OL = 1 - Om - Or
H0 = h / 2997.92458                       # 1/Mpc (c = 1)
rho_m = 2.775e11 * h**2 * Om              # M☉/Mpc³

# ---------- 1. Loi de Doroshkevich : fraction de masse avec λ₁ > x (σ = 1) ----------
rng = np.random.default_rng(1)
Ns = 2_000_000
cov = (np.ones((3, 3)) + 2 * np.eye(3)) / 15.0
diag = rng.multivariate_normal(np.zeros(3), cov, Ns)
off = rng.normal(0, np.sqrt(1 / 15.0), (Ns, 3))
Mt = np.zeros((Ns, 3, 3))
Mt[:, 0, 0], Mt[:, 1, 1], Mt[:, 2, 2] = diag.T
Mt[:, 0, 1] = Mt[:, 1, 0] = off[:, 0]; Mt[:, 0, 2] = Mt[:, 2, 0] = off[:, 1]; Mt[:, 1, 2] = Mt[:, 2, 1] = off[:, 2]
lam1 = np.linalg.eigvalsh(Mt)[:, -1]
lam1.sort()
F_of = lambda sig: 1 - np.searchsorted(lam1, 1 / sig) / Ns      # fraction multi-flux pour σ_lin = sig
sig_for = lambda F: 1 / lam1[int((1 - F) * Ns)]                  # σ_lin nécessaire pour une fraction F
dor = dict(P_lam1_pos=float(F_of(1e9)), sigma_pour_F={str(F): float(sig_for(F)) for F in [0.01, 0.1, 0.5]})
print('Doroshkevich : P(λ₁>0) =', round(dor['P_lam1_pos'], 4), '; σ_lin requis pour F = 1 %, 10 %, 50 % :',
      {k: round(v, 3) for k, v in dor['sigma_pour_F'].items()})

# ---------- 2. Spectre linéaire (Eisenstein & Hu 1998 sans oscillations), normalisé à σ8 ----------
def T_EH(k):  # k en 1/Mpc
    om, ob = Om * h**2, Ob * h**2; fb = Ob / Om
    s = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob**0.75)
    al = 1 - 0.328 * np.log(431 * om) * fb + 0.38 * np.log(22.3 * om) * fb**2
    G = Om * h * (al + (1 - al) / (1 + (0.43 * k * s)**4))
    q = k / h * (2.7255 / 2.7)**2 / G
    L = np.log(2 * np.e + 1.8 * q); C = 14.2 + 731 / (1 + 62.5 * q)
    return L / (L + C * q * q)
P0 = lambda k: k**ns * T_EH(k)**2
W = lambda x: 3 * (np.sin(x) - x * np.cos(x)) / x**3
s8raw = quad(lambda lk: (lambda k: k**3 * P0(k) * W(8 / h * k)**2 / (2 * np.pi**2))(np.exp(lk)), np.log(1e-5), np.log(1e3), limit=500)[0]
A = s8**2 / s8raw
P = lambda k: A * P0(k)

# ---------- 3. Croissance : ΛCDM et effet de c_s (rapport R(k,z)) ----------
E = lambda a: np.sqrt(Om * a**-3 + Or * a**-4 + OL)
lna_i = np.log(1e-3)
def D_of(z):
    a = 1 / (1 + z)
    I = quad(lambda x: 1 / (x * E(x))**3, 1e-6, a)[0]
    return 2.5 * Om * E(a) * I
D0 = D_of(0)
def ratio(k, cs, zs):
    """δ_c(k, c_s)/δ_c(k, 0) aux redshifts zs ; matière noire et baryons séparés (baryons sans pression)."""
    def rhs(N, y, cs):
        a = np.exp(N); H = H0 * E(a)
        dlnH = (-1.5 * Om * a**-3 - 2 * Or * a**-4) / E(a)**2
        oc = Oc * a**-3 / E(a)**2; ob = Ob * a**-3 / E(a)**2
        dc, db, tc, tb = y
        src = 1.5 * (oc * dc + ob * db)
        return [tc, tb, -(2 + dlnH) * tc + src - (cs * k / (a * H))**2 * dc, -(2 + dlnH) * tb + src]
    Ne = -np.log(1 + np.array(zs))                      # zs décroissants ⇒ Ne croissants
    out = []
    for c in (cs, 0.0):
        sol = solve_ivp(rhs, (lna_i, 0), [1, 1, 1, 1], t_eval=Ne, args=(c,), rtol=1e-6, atol=1e-10, method='LSODA')
        out.append(sol.y[0])
    return out[0] / out[1]

zs = [200, 100, 50, 30, 20, 15, 10, 8, 6, 5, 4, 3, 2, 1, 0.5, 0]
res = dict(doroshkevich=dor, cas={})

def summarize(name, kgrid, Rk):
    """Rk[i_z, i_k] : rapport de transfert ; renvoie σ_lin(z) et les redshifts des fractions F."""
    sig = []
    for iz, z in enumerate(zs):
        g = D_of(z) / D0
        integrand = kgrid**3 * P(kgrid) * Rk[iz]**2 / (2 * np.pi**2)
        sig.append(g * np.sqrt(np.trapezoid(integrand, np.log(kgrid))))
    sig = np.array(sig)
    zF = {}
    for F in [0.01, 0.1, 0.5]:
        sreq = sig_for(F)
        if sig[0] >= sreq: zF[str(F)] = '> 200'
        elif sig[-1] < sreq: zF[str(F)] = 'jamais (z < 0)'
        else:
            j = np.argmax(sig >= sreq)
            # interpolation en log(1+z)
            x0, x1 = np.log(1 + zs[j - 1]), np.log(1 + zs[j]); y0, y1 = np.log(sig[j - 1]), np.log(sig[j])
            zF[str(F)] = float(np.exp(x0 + (np.log(sreq) - y0) * (x1 - x0) / (y1 - y0)) - 1)
    res['cas'][name] = dict(sigma_lin={str(z): float(s) for z, s in zip(zs, sig)}, z_fraction_multiflux=zF)
    print(f'{name:28s} σ_lin(z=0) = {sig[-1]:8.2f}   z(1 %) = {zF["0.01"]}, z(10 %) = {zF["0.1"]}, z(50 %) = {zF["0.5"]}')

# mimétique minimal : coupure arbitraire k_max (en 1/Mpc)
for kmax in [1e2, 1e4, 1e6, 1e9]:
    kg = np.geomspace(1e-5, kmax, 4000)
    summarize(f'c_s = 0, k_max = {kmax:.0e}/Mpc', kg, np.ones((len(zs), len(kg))))

# terme γ(□φ)²
res['demi_mode'] = {}
for gam in [1e-11, 1e-10, 1e-9, 2e-9]:
    cs = np.sqrt(gam / (2 - 3 * gam))
    kg = np.geomspace(1e-5, 3e3, 160)
    Rk = np.array([ratio(k, cs, zs) for k in kg]).T
    summarize(f'γ = {gam:.0e} (c_s = {cs * 299792:.1f} km/s)', kg, Rk)
    hm = {}
    for iz, z in enumerate(zs):
        R = Rk[iz]
        if R.min() > 0.5: continue
        j = int(np.argmax(R < 0.5))                       # premier k où R < 1/2 ; R[j-1] ≥ 1/2
        f = (R[j - 1] - 0.5) / (R[j - 1] - R[j])
        khm = np.exp(np.log(kg[j - 1]) + f * (np.log(kg[j]) - np.log(kg[j - 1])))
        Mhm = 4 * np.pi / 3 * rho_m * (np.pi / khm)**3
        hm[str(z)] = dict(k_hm_par_Mpc=float(khm), M_hm_Msun=float(Mhm), M_hm_Msun_h=float(Mhm * h))
    res['demi_mode'][str(gam)] = dict(c_s_km_s=float(cs * 299792.458), par_z=hm)
    print('   M_hm [M☉/h] :', {z: '%.1e' % v['M_hm_Msun_h'] for z, v in hm.items() if float(z) in (0, 1, 3, 6, 10, 20)})

json.dump(res, open(rpath('caustique_zeldovich.json'), 'w'), indent=1, ensure_ascii=False)
