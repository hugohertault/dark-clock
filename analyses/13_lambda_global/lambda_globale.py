"""Conditions globales reliant Λ (constante unimodulaire) et C (poussière mimétique, ρ_c a³ = C).
Unités : 8πG/3 = 1 dans les parties analytiques (H² = Σρ)."""
from darkclock.paths import res as rpath
import sys, os, json, numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
out = {}

# ---------- A. Symétrie d'échelle : plat poussière+Λ, Ω_Λ(t) = tanh²x, x = (3/2) H_Λ t
#   a³ = (C/ρ_Λ) sinh² x : changer C <-> renormaliser a. Rien d'autre que x n'est physique.
xobs = np.arctanh(np.sqrt(0.6955))
out['A_x_obs'] = xobs
print(f"A. epoque observee : x0 = (3/2)H_Λ t0 = {xobs:.3f}  (Ω_Λ=0.6955)")

# ---------- B. Séquestrage (Kaloper-Padilla 2014) : ρ_Λ,eff = ¼⟨τ⟩ = -¼⟨ρ_m⟩ (poussière)
#  Λ>0 impossible (⟨ρ_m⟩>0). Λ<0, plat : a³ ∝ sin²x, x∈[0,π] -> ⟨ρ_m⟩ = 2|ρ_Λ| ; exigé 4|ρ_Λ|.
xs = np.linspace(1e-6, np.pi, 200001); w = np.sin(xs)**2
ratio_flat = np.pi / np.trapezoid(w, xs)
print(f"B. plat, Λ<0 : ⟨ρ_m⟩/|ρ_Λ| = {ratio_flat:.4f} (exigé : 4) -> pas de solution plate")
# fermé : H² = C/a³ - |L| - 1/a²  (k=+1). Cherche |L| tel que ⟨ρ_m⟩ = 4|L| (C=1)
def avg_ratio(L):
    # a_max : C/a³ - L - 1/a² = 0 ; t = ∫ da/(aH), 4-vol ∝ ∫ a³ dt = ∫ a² da/H
    amax = brentq(lambda a: 1/a**3 - L - 1/a**2, 1e-9, 1.0)
    H = lambda a: np.sqrt(max(1/a**3 - L - 1/a**2, 0))
    # changement de variable a = amax sin²u pour lisser les bords
    f_t = lambda u: (2*amax*np.sin(u)*np.cos(u)) / (amax*np.sin(u)**2 * H(amax*np.sin(u)**2) + 1e-300)
    f_v = lambda u: (2*amax*np.sin(u)*np.cos(u)) * (amax*np.sin(u)**2)**2 / (H(amax*np.sin(u)**2) + 1e-300)
    T = quad(f_t, 1e-8, np.pi/2 - 1e-9, limit=400)[0]
    V = quad(f_v, 1e-8, np.pi/2 - 1e-9, limit=400)[0]
    return (1.0 * T / V) / L, amax     # ⟨ρ_m⟩ = C·T/V
for L in [1e-2, 0.1, 1, 10, 100]:
    r, am = avg_ratio(L); print(f"   fermé |ρ_Λ|={L}: ⟨ρ_m⟩/|ρ_Λ| = {r:.2f}, a_max={am:.3f}")
Ls = brentq(lambda L: avg_ratio(L)[0] - 4, 0.1, 1e3)
r, am = avg_ratio(Ls)
Ok_max = (1/am**2) / (1/am**3)   # à l'expansion maximale : Ω_k/Ω_m = a_max (H=0 donc pas d'Ω usuel)
print(f"   solution autocohérente fermée : |ρ_Λ| = {Ls:.4f} C^-2, a_max = {am:.3f} ; Λ<0 et courbure ~ matière : exclu (Λ observé >0, |Ω_k|<1e-2)")
out['B'] = dict(flat_ratio=ratio_flat, closed_L=Ls, closed_amax=am)

# ---------- C. Action sur couche nulle / stationnaire. Densité lagrangienne sur couche :
#   R/2κ = ρ_m/2 + 2ρ_Λ. Poussière L=-ρ : L_tot = ρ_Λ - ρ_m/2 -> S(t)=0 <=> ρ_Λ = ½⟨ρ_m⟩_[0,t]
#   Poussière mimétique (contrainte nulle sur couche) : L_tot = ρ_Λ + ρ_m/2 > 0 -> jamais nulle.
#   Lagrangien L = p = 0 : L_tot = ρ_Λ + ρ_m/2 aussi. => ambigu (dépend du lagrangien de la poussière et du terme de bord).
def beta_epoch(beta):
    # ⟨ρ_m⟩/ρ_Λ = x / (sinh(2x)/4 - x/2) = 1/beta
    return brentq(lambda x: x/(np.sinh(2*x)/4 - x/2) - 1/beta, 1e-3, 10)
xC = beta_epoch(0.5); OLC = np.tanh(xC)**2
print(f"C. ρ_Λ = ½⟨ρ_m⟩ (S_sur couche=0, poussière L=-ρ) : x = {xC:.3f}, Ω_Λ = {OLC:.4f} si évalué aujourd'hui")
out['C'] = dict(x=xC, OmL=OLC)

# ajustement contraint aux données (avec radiation) : pour h donné, ω_m tel que ρ_Λ = ½⟨ρ_m⟩ sur [0,t0]
from darkclock.likelihood import observables, H_w0wa
from darkclock.constants import C as CC, OMR, OB
lna = np.linspace(np.log(1e-5), 0, 6000)
def chi2(h, omc):
    H = H_w0wa(lna, h, omc, OB)[:, None]; o = observables(lna, H, OB, omc+OB)
    return float(o['cmb'][0] + o['bao'][0] + o['sn'][0])
def cond(h, omc):
    a = np.exp(lna); om = omc+OB; ol = h**2-om-OMR
    H = np.sqrt(om*a**-3+OMR*a**-4+ol)       # unités 100 km/s/Mpc
    dt = 1/H                                 # dt = dlna/H
    T = np.trapezoid(dt, lna); V = np.trapezoid(a**3*dt, lna)
    return ol - 0.5*om*T/V
def omc_of(h): return brentq(lambda w: cond(h, w), 0.05, 0.3)
res = minimize_scalar(lambda h: chi2(h, omc_of(h)), bounds=(0.6, 0.8), method='bounded')
hC = res.x; omcC = omc_of(hC); c2 = res.fun
c2ref = chi2(0.6831, 0.1197)
print(f"   ajustement contraint : h={hC:.4f}, ω_c={omcC:.4f}, Ω_Λ={1-(omcC+OB+OMR)/hC**2:.4f}, χ²={c2:.2f}, Δχ² vs ΛCDM = {c2-c2ref:+.1f}")
out['C_fit'] = dict(h=hC, omc=omcC, chi2=c2, dchi2=c2-c2ref, chi2_lcdm=c2ref)
# famille β : quelle valeur de β faudrait-il ?
bobs = 1/(xobs/(np.sinh(2*xobs)/4 - xobs/2))
print(f"   β requis par les données : {bobs:.3f}")
out['C_beta_obs'] = bobs

# ---------- D. Univers fermé : masse mimétique totale M = 2π² ρ_m a³, invariant GM√Λ
#   GM√Λ = (3√3π/4) Ω_m √Ω_Λ |Ω_k|^{-3/2} (c=1) ; statique d'Einstein : π/2
for Ok in [1e-2, 2e-3]:
    g = 3*np.sqrt(3)*np.pi/4*0.31*np.sqrt(0.69)*Ok**-1.5
    print(f"D. |Ω_k|<{Ok}: GM√Λ > {g:.3g}  (une condition GM√Λ = O(1), ex. π/2 d'Einstein, est exclue)")
out['D'] = {str(Ok): 3*np.sqrt(3)*np.pi/4*0.31*np.sqrt(0.69)*Ok**-1.5 for Ok in [1e-2, 2e-3]}

# ---------- E. 4-volumes : cône passé (Sorkin) et diamant causal complet, en unités de Λ
#  plat poussière+Λ : Λ√V ne dépend que de x -> nombre pur, aucune échelle fixée
def a_of(x): return np.sinh(x)**(2/3)      # unités : C/ρ_Λ = 1, temps en 1/((3/2)H_Λ)
HL = 1.0; tfac = 1/(1.5*HL)                # t = x * tfac, H_Λ = 1 -> ρ_Λ = 1 (8πG/3=1) -> Λ = 3
def eta(x): return quad(lambda y: tfac/a_of(y), 1e-12, x, limit=200)[0]
eta_inf = eta(60)
def V_past(x0):
    e0 = eta(x0)
    return quad(lambda y: tfac*a_of(y)**3*4*np.pi/3*(e0-eta(y))**3, 1e-8, x0, limit=200)[0]
def V_diamond(xmax):
    # observateur suivi de x = 0 à xmax : rayon comobile min(η, η_∞ - η). Dans le futur de de Sitter le rayon
    # propre tend vers 1/H_Λ et le quadrivolume croît au taux 4π/(3 H_Λ³) par unité de temps : il diverge.
    f = lambda y: tfac*a_of(y)**3*4*np.pi/3*min(eta(y), eta_inf-eta(y))**3
    return quad(f, 1e-8, xmax, limit=400)[0]
Lam = 3.0
for x0 in [0.6, xobs, 2.0]:
    print(f"E. cône passé x0={x0:.2f} (Ω_Λ={np.tanh(x0)**2:.2f}) : Λ√V = {Lam*np.sqrt(V_past(x0)):.3f}")
diam = {str(xm): float(Lam*np.sqrt(V_diamond(xm))) for xm in [3, 6, 12, 24]}
print("   diamant causal complet : Λ√V tronqué à x_max =", {k: round(v, 3) for k, v in diam.items()}, " -> diverge (taux asymptotique 4π/(3H_Λ³))")
out['E'] = dict(past_obs=Lam*np.sqrt(V_past(xobs)), diamond_tronque=diam, diamond='infini')
json.dump(out, open(rpath('lambda_globale.json'), 'w'), indent=1)
