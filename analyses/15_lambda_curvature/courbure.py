"""Avec courbure, l'invariant sans dimension de poussière+Λ+k est μ = ρ_Λ C² (8πG/3=1, |k|=1, a = rayon de courbure)
μ = Ω_Λ Ω_m² / |Ω_k|³ à TOUTE époque (constante). C'est, au facteur 27/4 près, la constante du mouvement
α = 27 Ω_Λ Ω_m² / (4 Ω_k³) de K. Lake, Phys. Rev. Lett. 94 (2005) 201102.
Une condition qui fixe μ prédit |Ω_k| = (Ω_Λ Ω_m²/μ)^{1/3}. Les valeurs de Ω_k d'ordre 1 ainsi obtenues sont
comparées à la mesure par leur rapport, pas en nombre d'écarts-types : loin du meilleur ajustement la
vraisemblance n'est pas gaussienne, et les conditions « fermées » (Einstein statique, GM√Λ) exigent Ω_k < 0."""
from darkclock.paths import res as rpath
import numpy as np, json
OL, Om = 0.69, 0.31
out = {}
# vérification numérique de la constance de μ dans le temps (univers ouvert, Ω_k=0.0023)
Ok0 = 0.0023; a = np.logspace(-3, 2, 6); E2 = Om/a**3 + OL + Ok0/a**2
mu_t = (OL/E2)*(Om/a**3/E2)**2/((Ok0/a**2/E2)**3)
print("μ(a) constant ?", np.round(mu_t, 1))
mu_obs = OL*Om**2/Ok0**3; out['mu_obs_DESI'] = mu_obs; out['alpha_Lake'] = 27*mu_obs/4
lo, hi = OL*Om**2/(0.0023+2*0.0011)**3, OL*Om**2/(max(0.0023-2*0.0011, 1e-4))**3
print(f"μ observé (DESI DR2+CMB, Ω_k=0.0023±0.0011) : {mu_obs:.2e}  [2σ : > {lo:.2e}]")
print(f"   GM√Λ (fermé) = (3√3π/4)√μ = {3*np.sqrt(3)*np.pi/4*np.sqrt(mu_obs):.2e} ; R_courbure = {1/np.sqrt(Ok0):.0f} H0^-1")
conds = {
 'Einstein statique (μ = 4/27)': 4/27,
 'μ = 1 (aucun nombre)': 1.0,
 'GM√Λ = 1, fermé (μ = (4/(3√3π))²·... voir texte)': (4/(3*np.sqrt(3)*np.pi))**2,
}
# relation GM√Λ = (3√3π/4) √μ  =>  μ = (4 GM√Λ /(3√3π))²
for name, mu in conds.items():
    Ok = (OL*Om**2/mu)**(1/3); out[name] = Ok
    print(f"{name:45s}: |Ω_k| prédit = {Ok:.3f}  = {Ok/Ok0:.0f} fois la valeur mesurée")
# quel μ faudrait-il, et Ω_k pour des « grands nombres »
for name, mu in [('μ = 10^6', 1e6), ('μ = 10^9', 1e9), ('μ = 10^11', 1e11), ('μ = N_dS = 3π/GΛ ≈ 3e122', 3e122)]:
    Ok = (OL*Om**2/mu)**(1/3); print(f"{name:45s}: |Ω_k| = {Ok:.2e}")
json.dump(out, open(rpath('courbure.json'), 'w'), indent=1)

# ---------- conditions sur μ avec fermeture Ω_m + Ω_Λ + Ω_k = 1 imposée
# (a) au rapport Ω_m/Ω_Λ observé : |Ω_k|/(1 - Ω_k) = (Ω_Λ Ω_m²/μ)^(1/3) =: r, avec Ω_Λ Ω_m² évalué pour Ω_k = 0
out['fermeture_rapport_observe'] = {}
for name, mu, signe in [('Einstein statique (fermé)', 4/27, -1), ('μ = 1, ouvert', 1.0, +1), ('μ = 1, fermé', 1.0, -1),
                        ('GM√Λ = 1 (fermé)', (4/(3*np.sqrt(3)*np.pi))**2, -1)]:
    r = (OL*Om**2/mu)**(1/3)
    Ok = r/(1 + r) if signe > 0 else (-r/(1 - r) if r < 1 else None)
    out['fermeture_rapport_observe'][name] = Ok
    print(f"{name:28s}: Ω_k = {Ok:+.2f}" if Ok is not None else f"{name:28s}: pas de solution à ce rapport Ω_m/Ω_Λ")
# (b) à la courbure mesurée, quel produit Ω_Λ Ω_m² donnerait μ = 1 ?
out['OL_Om2_pour_mu_1'] = {'Ok=0.0023': 0.0023**3, 'Ok=0.0045 (2σ)': 0.0045**3, 'observe': OL*Om**2}
print(f"μ = 1 à la courbure mesurée exigerait Ω_Λ Ω_m² < {0.0045**3:.1e} (observé {OL*Om**2:.3f})")

# (c) ajustement contraint μ = 1 (ouvert) : h et ω_c libres, Ω_k fixé par μ et la fermeture
from scipy.optimize import brentq, minimize
from darkclock import likelihood as L
lna = np.linspace(np.log(1e-8), 0, 6000); ob = 0.02236
def Ok_de_mu(Omm, mu):
    f = lambda k: (1 - Omm - k)*Omm**2 - mu*k**3
    return brentq(f, 0.0, 1 - Omm)
def chi2_mu(p, mu):
    h, omc = p
    if not (0.3 < h < 1.2 and 0.01 < omc < 0.5): return 1e10
    Omm = (omc + ob)/h**2
    if Omm >= 1: return 1e10
    Ok = Ok_de_mu(Omm, mu) if np.isfinite(mu) else 0.0
    H = L.H_w0wa(lna, h, omc, ob, -1, 0, Ok*h**2)
    if not np.all(np.isfinite(H)): return 1e10
    o = L.observables(lna, H[:, None], ob, omc + ob, Ok*h**2); c = float(o['cmb'][0] + o['bao'][0] + o['sn'][0])
    return c if np.isfinite(c) else 1e10
ref = minimize(chi2_mu, [0.683, 0.1197], args=(np.inf,), method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-5))
out['ajustement_contraint'] = {}
for mu in [1.0, 1e3, 1e6]:
    best = min((minimize(chi2_mu, x0, args=(mu,), method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-5, maxiter=4000))
                for x0 in ([0.683, 0.1197], [0.6, 0.10], [0.8, 0.15], [0.5, 0.05])), key=lambda r: r.fun)
    h, omc = best.x; Omm = (omc + ob)/h**2
    out['ajustement_contraint'][f'mu={mu:g}'] = dict(h=float(h), omega_c=float(omc), Omega_k=float(Ok_de_mu(Omm, mu)),
                                                    dchi2_vs_plat=float(best.fun - ref.fun))
    print(f"μ = {mu:g} imposé (ouvert) : h = {h:.3f}, ω_c = {omc:.4f}, Ω_k = {Ok_de_mu(Omm, mu):.4f}, Δχ² = {best.fun - ref.fun:+.1f}")
json.dump(out, open(rpath('courbure.json'), 'w'), indent=1, ensure_ascii=False)
