"""Avec courbure, l'invariant sans dimension de poussière+Λ+k est μ = ρ_Λ C² (8πG/3=1, |k|=1, a = rayon de courbure)
μ = Ω_Λ Ω_m² / |Ω_k|³ à TOUTE époque (constante). Une condition qui fixe μ prédit |Ω_k| = (Ω_Λ Ω_m²/μ)^{1/3}."""
from darkboson.paths import res as rpath
import numpy as np, json
OL, Om = 0.69, 0.31
out = {}
# vérification numérique de la constance de μ dans le temps (univers ouvert, Ω_k=0.0023)
Ok0 = 0.0023; a = np.logspace(-3, 2, 6); E2 = Om/a**3 + OL + Ok0/a**2
mu_t = (OL/E2)*(Om/a**3/E2)**2/((Ok0/a**2/E2)**3)
print("μ(a) constant ?", np.round(mu_t, 1))
mu_obs = OL*Om**2/Ok0**3; out['mu_obs_DESI'] = mu_obs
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
    print(f"{name:45s}: |Ω_k| prédit = {Ok:.3f}  -> {(Ok-0.0023)/0.0011:.0f}σ des données")
# quel μ faudrait-il, et Ω_k pour des « grands nombres »
for name, mu in [('μ = 10^6', 1e6), ('μ = 10^9', 1e9), ('μ = 10^11', 1e11), ('μ = N_dS = 3π/GΛ ≈ 3e122', 3e122)]:
    Ok = (OL*Om**2/mu)**(1/3); print(f"{name:45s}: |Ω_k| = {Ok:.2e}")
json.dump(out, open(rpath('courbure.json'), 'w'), indent=1)
