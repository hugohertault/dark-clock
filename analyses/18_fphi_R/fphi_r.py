"""Couplage direct F(φ)R du champ mimétique (φ = temps propre cosmique) et tension de Hubble.

Action (repère de Jordan, 8πG0 = 1) :
  S = ∫√-g [ F(φ) R/2 + λ (g^{μν}∂φ∂φ + 1) − V(φ) ] + S_matière
Comme φ = t, F(φ) est une fonction libre du temps : G_eff(t) = G0/F(t).
Équations de fond (dérivées dans FPHI_R.md) :
  00 :  3 F H² + 3 H Ḟ = ρ_b + ρ_r + ε + V          →  H² (F + dF/dln a) = ρ/3
  φ  :  d(ε a³)/dt = a³ ( −dV/dt + Ḟ R/2 ),  R = 6(Ḣ + 2H²)
=> quand F varie pendant l'ère de matière (R ≠ 0), de l'énergie est versée dans la poussière mimétique :
   ω_c,tard ≈ ω_c,tôt + δ ω_m /2.  En ère de rayonnement R ≈ 0 et rien n'est versé.

Profils : F = 1 − δ S(a), G_tôt/G0 = 1/(1−δ)
  A « plateau » : S = 1 pour z > z_t (y compris BBN)  -> prior BBN G_BBN/G0 = 0.98 ± 0.03 (Alvey+ 1910.10730)
  B « bosse »   : S = 1 seulement pour z_t < z < 1e5 (BBN intacte)
Vraisemblance CMB (les priors de distance supposent G standard, donc inutilisables ici) :
  - θ* (100θ* = 1.04110 ± 0.00031, Planck 2018), relatif au ΛCDM Planck calculé avec le même code ;
  - rapport d'amortissement θ_D/θ_s (queue de Silk), calibré pour qu'un G uniforme de +2.2 % soit 1σ
    (Lamine et al. 2407.15553 : G_CMB/G_lab = 1.014 ± 0.022 avec Planck TTTEEE seul) ;
  - priors ω_b = 0.02237 ± 0.00015, ω_c,tôt = 0.1200 ± 0.0012 (hauteurs des pics, inchangées par G uniforme car z_eq inchangé).
+ DESI DR2 BAO + Pantheon+ (z>0.01), + SH0ES 73.04 ± 1.04 en option.
"""
import numpy as np, pandas as pd, json, sys
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
D = '/tmp/dl/'
C = 2997.92458; OMG = 2.4728e-5; OMR = OMG*(1+0.2271*3.044)
# ---------------- données
bz, bv, bq = [], [], []
for l in open(D+'desi_gaussian_bao_ALL_GCcomb_mean.txt'):
    if l.startswith('#'): continue
    z, v, q = l.split(); bz.append(float(z)); bv.append(float(v)); bq.append(q)
bz = np.array(bz); bv = np.array(bv); bq = np.array(bq)
bicov = np.linalg.inv(np.loadtxt(D+'desi_gaussian_bao_ALL_GCcomb_cov.txt'))
sn = pd.read_csv(D+'pp.dat', sep=r'\s+'); n = len(sn)
cov = np.fromfile(D+'pp.cov', sep=' '); assert int(cov[0]) == n; cov = cov[1:].reshape(n, n)
m = sn.zHD.values > 0.01
zs = sn.zHD.values[m]; zh = sn.zHEL.values[m]; mb = sn.m_b_corr.values[m]
Lc = cholesky(cov[np.ix_(m, m)], lower=True); u = solve_triangular(Lc, np.ones(m.sum()), lower=True); uu = u@u
H0S = (73.04, 1.04)
# ---------------- grille
lna = np.linspace(np.log(1e-9), 0, 9000); a = np.exp(lna); d = lna[1]-lna[0]; z = 1/a-1
def zstar(ob, om):
    g1 = 0.0783*ob**-0.238/(1+39.5*ob**0.763); g2 = 0.560/(1+21.1*ob**1.81)
    return 1048*(1+0.00124*ob**-0.738)*(1+g1*om**g2)
def zdrag(ob, om):
    b1 = 0.313*om**-0.419*(1+0.607*om**0.674); b2 = 0.238*om**0.223
    return 1291*om**0.251/(1+0.659*om**0.828)*(1+b1*ob**b2)
def step(x, x0, w): return 0.5*(1+np.tanh((x-x0)/w))
def Sprof(kind, zt, w=0.25):
    s = step(-lna, np.log1p(zt), w)            # 1 pour z > zt
    if kind == 'B': s = s*(1-step(-lna, np.log1p(1e5), 1.0))   # allumage lent en ère de rayonnement
    return s
def cumint(f): return np.concatenate([[0], np.cumsum(0.5*(f[1:]+f[:-1])*d)])
def background(h, omc, ob, delta, kind, zt, it=3):
    F = 1-delta*Sprof(kind, zt); Fp = np.gradient(F, lna)
    rb = ob*a**-3/C**2; rr = OMR*a**-4/C**2
    eps = omc*a**-3/C**2; Lam = 0.0
    for _ in range(it):
        # Λ fixé par H(z=0)=h  (F=1, F'=0 aujourd'hui)
        Lam = (h/C)**2*(F[-1]+Fp[-1]) - rb[-1]-rr[-1]-eps[-1]
        H2 = (rb+rr+eps+Lam)/(F+Fp)
        if np.any(H2 <= 0): return None
        H = np.sqrt(H2); dlnH = np.gradient(np.log(H), lna)
        # R/2 = 3(Ḣ+2H²) = 3H²(dlnH/dlna + 2) ; d(εa³)/dlna = a³ F' R/2 (8πG0=1).
        # En unités ω/C² (ρ̃ = ρ/3) : d(ε̃a³)/dlna = a³ F' H²(dlnH/dlna + 2)
        src = a**3*Fp*H2*(dlnH+2)
        eps = (omc/C**2 + cumint(src))*a**-3
        if np.any(eps < 0): return None
    return H, F, eps*C**2*a**3
def xe_of_z(zz):  # histoire d'ionisation schématique (H + He), sert seulement au rapport θ_D/θ_s
    return 1.08*0.5*(1+np.tanh((zz-1090)/85))+1e-3
def cmb_quant(H, ob, omc, Grec):
    f = 1/(a*H); chi = cumint(f); chi = chi[-1]-chi
    Rb = 3*ob/(4*OMG)*a; cs = 1/np.sqrt(3*(1+Rb))
    rs_c = cumint(cs*f)+cs[0]*f[0]
    zst = zstar(ob, (ob+omc)*Grec); zd = zdrag(ob, (ob+omc)*Grec)
    I = lambda arr, zz: np.interp(-np.log1p(zz), lna, arr)
    rs = I(rs_c, zst); rd = I(rs_c, zd); DM = I(chi, zst)
    # amortissement : k_D^-2 = ∫ dη /(6(1+R) n_e σT a) [R²/(1+R) + 16/15],  dη = dlna/(aH)
    ne_sT_a = 2.3e-5*(ob/0.0224)*xe_of_z(z)*a**-2     # n_e σ_T a en 1/Mpc (normalisation sans importance)
    g = f/(6*(1+Rb)*ne_sT_a)*(Rb**2/(1+Rb)+16/15)
    kD2 = I(cumint(g), zst); rD = np.pi*np.sqrt(kD2)
    return dict(theta=rs/DM, damp=rD/rs, rd=rd, chi=chi)
# ---------------- référence ΛCDM Planck dans ce code
REF = background(0.6736, 0.1200, 0.02237, 0.0, 'A', 500)
qref = cmb_quant(REF[0], 0.02237, 0.1200, 1.0)
FD = 147.09/qref['rd']
TH0 = qref['theta']; DAMP0 = qref['damp']
# calibration de la queue d'amortissement : G uniforme +2.2 % (à θ fixé, rapport ∝ G^{1/4}) = 1σ
def damp_shift_uniformG(Gfac):
    H = REF[0]*np.sqrt(Gfac); q = cmb_quant(H, 0.02237, 0.1200, Gfac)
    return q['damp']/DAMP0-1
SIG_DAMP = abs(damp_shift_uniformG(1.022))
def Gat(F, zz): return 1/np.interp(-np.log1p(zz), lna, F)
def chi2(p, kind, zt, shoes, out=False):
    h, omc, ob, delta = p
    if not (0.6 < h < 0.8 and 0.08 < omc < 0.16 and -0.2 < delta < 0.5): return 1e10
    bg = background(h, omc, ob, delta, kind, zt)
    if bg is None: return 1e10
    H, F, epsa3 = bg; Grec = Gat(F, 1090)
    omc_rec = float(np.interp(-np.log1p(1090), lna, epsa3))   # ω_c vu par le CMB (le couplage verse/retire de la poussière)
    q = cmb_quant(H, ob, omc_rec, Grec)
    c_th = ((q['theta']/TH0-1)/(0.00031/1.04110))**2
    c_dp = ((q['damp']/DAMP0-1)/SIG_DAMP)**2
    c_pr = ((ob-0.02237)/0.00015)**2+((omc_rec-0.1200)/0.0012)**2
    c_bbn = ((Gat(F, 1e9)-0.98)/0.03)**2
    chi_ = q['chi']; rd = FD*q['rd']
    DM = np.interp(-np.log1p(bz), lna, chi_); DH = 1/np.interp(-np.log1p(bz), lna, H)
    DV = (bz*DM**2*DH)**(1/3)
    th = np.where(bq == 'DM_over_rs', DM, np.where(bq == 'DH_over_rs', DH, DV))/rd
    db = th-bv; c_bao = db@bicov@db
    dl = (1+zh)*np.interp(-np.log1p(zs), lna, chi_); mu = 5*np.log10(dl)+25
    r = solve_triangular(Lc, mb-mu, lower=True); c_sn = r@r-(u@r)**2/uu
    c_sh = ((100*h-H0S[0])/H0S[1])**2 if shoes else 0.0
    tot = c_th+c_dp+c_pr+c_bbn+c_bao+c_sn+c_sh
    if out:
        return dict(H0=100*h, omc_init=omc, omc_rec=omc_rec, omc_tard=float(epsa3[-1]), ob=ob, delta=delta, G_rec=float(Grec),
                    G_BBN=float(Gat(F, 1e9)), chi2_tot=float(tot), theta=float(c_th), damp=float(c_dp), priors=float(c_pr),
                    bbn=float(c_bbn), bao=float(c_bao), sn=float(c_sn), shoes=float(c_sh), rd=float(rd))
    return tot if np.isfinite(tot) else 1e10
def fit(kind, zt, shoes, fix_delta=None):
    best = None
    for x0 in ([0.68, 0.12, 0.02237, 0.0], [0.70, 0.12, 0.02237, 0.05], [0.72, 0.12, 0.02237, 0.12]):
        if fix_delta is not None:
            f = lambda q: chi2([q[0], q[1], q[2], fix_delta], kind, zt, shoes)
            r = minimize(f, x0[:3], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-4, maxiter=6000))
            x = list(r.x)+[fix_delta]
        else:
            r = minimize(chi2, x0, args=(kind, zt, shoes), method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-4, maxiter=10000))
            x = list(r.x)
        if best is None or r.fun < best[0]: best = (r.fun, x)
    return chi2(best[1], kind, zt, shoes, out=True)
if __name__ == '__main__':
    print('SIG_DAMP =', SIG_DAMP, ' (rapport θ_D/θ_s, 1σ)')
    res = {}
    res['LCDM_sans'] = fit('A', 500, False, fix_delta=0.0)
    res['LCDM_SH0ES'] = fit('A', 500, True, fix_delta=0.0)
    for k in ('LCDM_sans', 'LCDM_SH0ES'): print(k, res[k], flush=True)
    for kind in ('A', 'B'):
        for zt in (150, 400, 800):
            for shoes in (False, True):
                key = f'{kind}_{zt}_{"SH0ES" if shoes else "sans"}'
                res[key] = fit(kind, zt, shoes); print(key, {k: round(v, 4) for k, v in res[key].items()}, flush=True)
    # balayage à δ imposé (profil B, z_t = 400) : combien coûte chaque % de G ?
    for dl in (0.04, 0.08, 0.15):
        key = f'B_400_delta{dl}'; res[key] = fit('B', 400, False, fix_delta=dl)
        print(key, {k: round(v, 4) for k, v in res[key].items()}, flush=True)
    json.dump(res, open('/tmp/fphi_r.json', 'w'), indent=1)
