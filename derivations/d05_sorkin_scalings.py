"""D5. Λ de Sorkin : lois d'échelle et pourquoi aucun lissage ne conserve l'ordre de grandeur.

Unimodulaire : Λ et le 4-volume V sont conjugués (ΔΛ ΔV ~ ℏ). Ensemble causal : V = N ℓ_P⁴, ΔN ~ √N
  ⇒ Λ ~ ±1/√V  (unités de Planck).
(a) Ère dominée par une composante w : a ∝ t^{2/(3(1+w))}, V ∝ t⁴, ρ_crit ∝ H² ∝ t⁻².
    Donc Λ/ρ_crit ∝ t² V^{-1/2} = constante : Ω_Λ est le même à toutes les époques (Λ « traque » H²).
(b) Généralisation fractionnaire : Var B_H(V) = V^{2H} ⇒ σ_Λ ∝ V^{H−1} ⇒ σ_Ω ∝ t^{4H−2}.
    H < ½ (anti-corrélé, « conservation ») : σ_Ω décroît avec t — mauvais sens.
    Amplitude requise : α = 0,74 N₀^{½−H}, N₀ = 10^{242,8}.
(c) Lissage exponentiel de mémoire δ en ln V du processus simulé Λ = α B(V)/V, B brownien en V, à histoire
    de volume fixée (sans rétroaction de Λ sur V) : Cov[Λ(Ve^-u), Λ(Ve^-v)] V/α² = e^{min(u,v)}, d'où
    Var(Λ_s) V/α² = 2/(2−δ) ≥ 1 pour δ < 2 : le lissage ne réduit pas la variance (le passé fluctue davantage).
(d) Énergie quadratique ⟨ΔN²⟩/V² ~ 1/V ~ 10^{-243} au lieu de 10^{-122}.
"""
import sympy as sp

t, w, Hh, delta, u, s = sp.symbols('t w H_h delta u s', positive=True)
a = t**(2/(3*(1 + w)))
Hub = sp.diff(a, t)/a
# V ∝ t⁴ : volume du passé causal ~ (horizon)³ × t ∝ t⁴ pour a ∝ t^p, p < 1
V = t**4
ratio = sp.simplify((1/sp.sqrt(V))/Hub**2)
print('(a) Λ_Sorkin/H² ∝', ratio)
assert sp.diff(ratio, t) == 0

sig_Om = sp.simplify(V**(Hh - 1)/Hub**2)
expo = sp.simplify(sp.diff(sp.log(sig_Om), t)*t)
print('(b) σ_Ω ∝ t^(', expo, ')')
assert sp.simplify(expo - (4*Hh - 2)) == 0
import math
for H in [3/8, 0.5, 0.6, 0.8, 0.9, 0.95]:
    print(f'    H = {H:<5}: log10 α requis = {math.log10(0.74) + 242.8*(0.5 - H):+.1f}')

# (c) Λ_s(V) = ∫_0^∞ du e^{-u/δ}/δ Λ(V e^{-u}), avec Λ = α B(V)/V et Cov[B(V1), B(V2)] = min(V1, V2)
v = sp.symbols('v', positive=True)
def var_smooth(d0):
    # V Cov/α² = e^{min(u,v)} ; par symétrie, deux fois le domaine u < v
    inner = sp.integrate(sp.exp(-u/d0)/d0*sp.exp(u), (u, 0, v))
    return sp.simplify(2*sp.integrate(sp.exp(-v/d0)/d0*inner, (v, 0, sp.oo)))
for d0 in [sp.Rational(1, 10), sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2)]:
    val = var_smooth(d0)
    print(f'(c) δ = {d0} : V Var(Λ_s)/α² = {val}')
    assert sp.simplify(val - 2/(2 - d0)) == 0
print('    soit 2/(2−δ) pour δ < 2 : 1 sans lissage (δ → 0), 2 pour δ = 1')

N0 = 10**242.8
print(f'(d) énergie quadratique : Λ ℓ_P² ~ 1/N₀ = 10^{-242.8:.1f}, contre ~ 1/√N₀ = 10^{-121.4:.1f} observé')
print('D5 OK')
