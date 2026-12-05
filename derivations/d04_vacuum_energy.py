"""D4. Énergie du vide : ce que le mode conforme (unimodulaire / mimétique) dégravite, et ce qu'il ne dégravite pas.

(a) Gravité unimodulaire en FLRW. Seule la partie sans trace des équations d'Einstein est imposée.
    En FLRW elle se réduit à  Ḣ = −½ Σ(ρ_i + p_i)  (8πG = 1). Une énergie du vide (p = −ρ) en disparaît.
    Si la matière échange de l'énergie avec un terme de vide V(t) (ρ̇_m + 3H(ρ_m+p_m) = −V̇), alors
    l'intégration redonne  3H² = ρ_m + V(t) + Λ_c : une constante est absorbée dans Λ_c,
    mais toute VARIATION de V gravite intégralement.
(b) Portail de Higgs : V_H = −μ²|H|² + λ_H|H|⁴, v² = μ²/λ_H, V_min = −λ_H v⁴/4.
    À λ_H fixé, δV_min/V_min = 4 δv/v. Pour δv/v = 0,8 % : ΔV ≈ 3,7·10⁶ GeV⁴.
(c) Rescaling de Weyl : g_E = (1+F) g_J. Masses m_E = m_J (1+F)^{-1/2}, V_E = V_J (1+F)^{-2},
    donc V/m⁴ est invariant : seul ce rapport est physique.
"""
import sympy as sp

t = sp.symbols('t')
H, rm, pm, V = [sp.Function(n)(t) for n in ['H', 'rho_m', 'p_m', 'V']]
d = lambda f: sp.diff(f, t)
Lc = sp.symbols('Lambda_c')

# (a) équation sans trace + échange d'énergie
tracefree = {d(H): -(rm + pm)/2}                 # le vide (ρ+p = 0) n'apparaît pas
exchange = {d(rm): -3*H*(rm + pm) - d(V)}
F = 3*H**2 - rm - V                             # candidat « constante d'intégration »
dF = sp.simplify(d(F).subs(tracefree).subs(exchange))
print('(a) d/dt[3H² − ρ_m − V] =', dF)
assert dF == 0
print('    ⇒ 3H² = ρ_m + V(t) + Λ_c : la partie constante de V est absorbée, sa variation gravite.')

# (b) Higgs
mu2, lh, h = sp.symbols('mu2 lambda_H h', positive=True)
VH = -mu2*h**2/2 + lh*h**4/4                     # h = √2 |H|
vev = sp.solve(sp.diff(VH, h), h)
vev = [s for s in vev if s != 0][0]
Vmin = sp.simplify(VH.subs(h, vev))
print('(b) v =', vev, ', V_min =', Vmin, '= −λ_H v⁴/4 :', sp.simplify(Vmin + lh*vev**4/4) == 0)
dlnV_dlnv = sp.simplify(sp.diff(sp.log(-Vmin), mu2)/sp.diff(sp.log(vev), mu2))
print('    d ln|V_min| / d ln v (λ_H fixé) =', dlnV_dlnv)
assert dlnV_dlnv == 4
v0, mh = 246.22, 125.25
lam0 = mh**2/(2*v0**2)
VEW = lam0*v0**4/4
dV = 4*0.008*VEW
# densité totale à la recombinaison (Planck 2018) : ρ_crit,0 = 8,1·10⁻⁴⁷ h² GeV⁴
h0, om, zs, zeq = 0.6766, 0.311, 1090., 3400.
rho_rec = 8.098e-47*h0**2*om*(1 + zs)**3*(1 + (1 + zs)/(1 + zeq))
print(f'    λ_H = {lam0:.3f}, V_EW = {VEW:.3e} GeV⁴, ΔV(0,8 %) = {dV:.2e} GeV⁴')
print(f'    ρ_tot(z = 1090) = {rho_rec:.2e} GeV⁴  ⇒ ΔV/ρ = {dV/rho_rec:.1e}')

# (c) Weyl
Fx, VJ, mJ = sp.symbols('F V_J m_J', positive=True)
VE = VJ/(1 + Fx)**2
mE = mJ/sp.sqrt(1 + Fx)
print('(c) V_E/m_E⁴ − V_J/m_J⁴ =', sp.simplify(VE/mE**4 - VJ/mJ**4))
assert sp.simplify(VE/mE**4 - VJ/mJ**4) == 0
print('D4 OK')
