"""Accrétion secondaire auto-similaire sur une graine ponctuelle (Fillmore & Goldreich 1984, ε = 1 ;
Bertschinger 1985), orbites radiales sans collisions, univers Einstein-de Sitter.

But : localiser la caustique externe (premier pli de la carte lagrangienne après le passage au centre)
sans dépendre d'un pas de temps ni d'un nombre de coquilles. Dans la solution auto-similaire toutes les
coquilles suivent la même trajectoire λ(ξ), avec λ = r/r_ta(t), r_ta ∝ t^(8/9) le rayon de retournement
courant et ξ = ln(t/t_ta) le temps écoulé depuis le retournement de la coquille :

    λ'' + (7/9) λ' - (8/81) λ = -(2/9) M(λ)/λ²,      λ(0) = 1, λ'(0) = -8/9,

où M(λ) est la masse intérieure à λ en unités de (4π/3) ρ_fond r_ta³, donc M(λ)/λ³ est la densité moyenne
en unités du fond et M(1) = (3π/4)². La masse d'une coquille varie comme t_ta^(2/3) :

    M(λ) = M(1) ∫ dξ (2/3) e^(-2ξ/3) 1[|λ(ξ)| < λ].

On itère trajectoire <-> profil de masse jusqu'au point fixe. À temps fixé, la position d'une coquille en
fonction de son indice lagrangien est λ(ξ) : les plis (caustiques) sont les maxima locaux de |λ(ξ)|, et le
premier est la caustique externe. Les contrôles portent sur l'adoucissement au centre, la durée intégrée et
la tolérance. Sortie : results/caustique_autosimilaire.json."""
from darkclock.paths import res as rpath
import numpy as np, json
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
MTA = (3*np.pi/4)**2

def trajectory(Mfun, xi_max, soft, rtol):
    def rhs(xi, y):
        x, v = y; r = abs(x)
        return [v, -(7/9)*v + (8/81)*x - (2/9)*Mfun(r)*x/(r*r + soft*soft)**1.5]
    sol = solve_ivp(rhs, (0, xi_max), [1.0, -8/9], method='DOP853', rtol=rtol, atol=1e-12, dense_output=True)
    xi = np.linspace(0, xi_max, int(xi_max*20000) + 1)
    return xi, np.abs(sol.sol(xi)[0])

def mass_profile(xi, lam, grid):
    """Masse intérieure à λ. Les coquilles plus anciennes que ξ_max (poids e^(-2ξ_max/3)) oscillent toutes sous
    l'enveloppe lam_env : au-dessus on les compte à l'intérieur, en dessous le profil est prolongé en loi de puissance."""
    w = (2/3)*np.exp(-2*xi/3)*np.gradient(xi)
    order = np.argsort(lam); cum = np.cumsum(w[order])
    M = MTA*(np.interp(grid, lam[order], cum, left=0.0) + np.exp(-2*xi[-1]/3))
    lam_env = lam[xi > xi[-1] - 0.5].max()
    fit = (grid > 3*lam_env) & (grid < 30*lam_env)
    p = np.polyfit(np.log(grid[fit]), np.log(M[fit]), 1)
    low = grid <= 3*lam_env
    M[low] = np.exp(np.polyval(p, np.log(grid[low])))
    return M

def solve(xi_max=6.0, soft=1e-4, rtol=1e-9, n_iter=60):
    grid = np.geomspace(1e-5, 1.0, 600)
    M = MTA*grid**0.75                                            # départ : pente asymptotique ρ ∝ r^(-9/4)
    for it in range(n_iter):
        lg, lM = np.log(grid), np.log(M)
        Mfun = lambda r: MTA if r >= 1 else np.exp(np.interp(np.log(max(r, 1e-300)), lg, lM, left=lM[0]))
        xi, lam = trajectory(Mfun, xi_max, soft, rtol)
        Mn = mass_profile(xi, lam, grid)
        err = np.max(np.abs(Mn/M - 1)[grid > 0.02]); M = 0.5*M + 0.5*Mn
        if err < 1e-5: break
    # caustiques : maxima locaux de |λ(ξ)| après le premier passage au centre
    i = np.where((lam[1:-1] > lam[:-2]) & (lam[1:-1] >= lam[2:]))[0] + 1
    caust = []
    for j in i[:8]:
        p = np.polyfit(xi[j-1:j+2], lam[j-1:j+2], 2); xm = -p[1]/(2*p[0]); caust.append((float(xm), float(np.polyval(p, xm))))
    lc = caust[0][1]; Mfun = lambda r: np.interp(r, grid, M)
    i_c = int(np.argmin(abs(xi - caust[0][0])))
    dens = lambda r: Mfun(r)/r**3
    l200 = brentq(lambda r: dens(r) - 200, 1e-3, 1.0)
    sel = (grid > 0.01) & (grid < 0.1); slope = np.polyfit(np.log(grid[sel]), np.log(M[sel]), 1)[0] - 3
    # nombre de flux à l'intérieur du rayon λ : 1 (chute) + 2 par caustique plus externe que λ
    return dict(xi_max=xi_max, adoucissement=soft, rtol=rtol, iterations=it+1, residu=float(err),
                caustique_externe_sur_r_ta=lc, t_caustique_sur_t_ta=float(np.exp(caust[0][0])),
                caustiques_sur_r_ta=[c[1] for c in caust],
                densite_moyenne_dans_caustique_sur_fond=float(dens(lc)), M_caustique_sur_M_ta=float(Mfun(lc)/MTA),
                R200m_sur_r_ta=float(l200), R200m_sur_r_caustique=float(l200/lc), r_caustique_sur_R200m=float(lc/l200),
                pente_densite_0p01_0p1_rta=float(slope))

if __name__ == '__main__':
    ref = solve()
    print(json.dumps(ref, indent=1))
    conv = []
    for kw in [dict(xi_max=4.0), dict(xi_max=5.0), dict(xi_max=5.0, soft=3e-4), dict(xi_max=5.0, rtol=1e-7)]:
        r = solve(**kw); conv.append(dict(kw, caustique_externe_sur_r_ta=r['caustique_externe_sur_r_ta'],
                    densite_moyenne_dans_caustique_sur_fond=r['densite_moyenne_dans_caustique_sur_fond'],
                    r_caustique_sur_R200m=r['r_caustique_sur_R200m']))
        print(conv[-1], flush=True)
    ref['convergence'] = conv
    ref['reference_Bertschinger_1985'] = dict(caustique_externe_sur_r_ta=0.364)
    json.dump(ref, open(rpath('caustique_autosimilaire.json'), 'w'), indent=1)
