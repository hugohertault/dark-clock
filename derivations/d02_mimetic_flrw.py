"""D2. Équations cosmologiques du champ mimétique, dérivées de l'action en minisuperespace.

Action (8πG = 1, signature −+++), Chamseddine–Mukhanov (2013), Chamseddine–Mukhanov–Vikman (2014) :
    S = ∫ d⁴x √−g [ R/2 + λ (g^{μν}∂_μφ∂_νφ + 1) − V(φ) ] + S_m
FLRW plat ds² = −N(t)² dt² + a(t)² dx², φ = φ(t), λ = λ(t), matière sans pression ρ_m = ρ₀/a³.
À une dérivée totale près, √−g R/2 = −3 a ȧ²/N, et L_m = −N ρ₀.

Résultats démontrés (assertions sympy) :
    δλ : φ̇² = N²              ⇒ φ = t en jauge N = 1 : le mode conforme est l'horloge cosmique
    δN : 3H² = ε + V + ρ_m     avec ε ≡ −2λ (densité de la « poussière » mimétique)
    δφ : d(a³ε)/dt = −a³ dV/dt  ⇔ ε̇ + 3Hε = −V̇  (échange d'énergie poussière ↔ potentiel)
    δa : 2ä/a + H² = V          ⇔ p_mimétique = −V, la poussière ε est sans pression
    Bianchi : d/dt(δN) combiné à δφ redonne δa (les équations sont cohérentes)
"""
import sympy as sp

t = sp.symbols('t')
N, a, phi, lam = [sp.Function(n)(t) for n in ['N', 'a', 'phi', 'lambda']]
V = sp.Function('V')
rho0 = sp.symbols('rho_0', positive=True)
d = lambda f, n=1: sp.diff(f, t, n)

L = -3*a*d(a)**2/N + N*a**3*(lam*(-d(phi)**2/N**2 + 1) - V(phi)) - N*rho0


def EL(q):
    return sp.diff(L, q) - d(sp.diff(L, d(q)))


def gauge(e):
    """Jauge N = 1 et solution de la contrainte φ = t."""
    e = e.subs(N, 1).doit().subs(phi, t).doit()
    # V'(φ)|_{φ=t} = dV/dt puisque φ = t
    e = e.replace(lambda x: isinstance(x, sp.Subs), lambda x: d(V(t)))
    return sp.simplify(e)


H = d(a)/a
eps = -2*lam

e_lam = sp.factor(EL(lam))
print('δλ :', e_lam, '= 0   ⇒ φ̇² = N²  ⇒ φ = t (N = 1)')
assert sp.simplify(e_lam - a**3*(N**2 - d(phi)**2)/N) == 0

e_N = gauge(EL(N))
assert sp.simplify(e_N/a**3 - (3*H**2 - eps - V(t) - rho0/a**3)) == 0
print('δN : 3H² = ε + V + ρ₀/a³   avec ε ≡ −2λ')

e_phi = gauge(EL(phi))
assert sp.simplify(e_phi - (-(d(a**3*eps) + a**3*d(V(t))))) == 0
print('δφ : d(a³ε)/dt = −a³ dV/dt   ⇔   ε̇ + 3Hε = −V̇')

e_a = gauge(EL(a))
assert sp.simplify(e_a/(3*a**2) - (2*d(a, 2)/a + H**2 - V(t))) == 0
print('δa : 2ä/a + H² = V   ⇒ p_tot = −V : la partie ε est une poussière sans pression')

# Bianchi : dériver δN, éliminer λ̇ par δφ et λ par δN : on doit retrouver δa.
lam_N = sp.solve(sp.Eq(e_N, 0), lam)[0]
lamdot_phi = sp.solve(sp.Eq(e_phi, 0), d(lam))[0].subs(lam, lam_N)
resid = sp.simplify(d(lam_N) - lamdot_phi)
acc_eq = sp.simplify(e_a.subs(lam, lam_N))
print('Bianchi : [d/dt(δN) − δφ] / [δa] =', sp.simplify(resid/acc_eq))
assert sp.simplify(resid/acc_eq).free_symbols <= {t} and not sp.simplify(resid/acc_eq).has(V)

# Fluide équivalent
print('\nFluide sombre équivalent : ρ = ε + V, p = −V, w = −V/(ε+V).')
print('Si ε ≥ 0 et V ≥ 0 : −1 ≤ w ≤ 0 ; pas de franchissement fantôme, w = −1 seulement si ε = 0.')
print('Solution exacte : a³ε = C − ∫ a³ V̇ dt   (C ↔ ω_c « primordial »).')

# Reconstruction d'un fond quelconque (ρ_c, ρ_DE, w)
rc, rde, w = sp.symbols('rho_c rho_DE w')
Vr = -w*rde
er = rc + (1 + w)*rde
assert sp.simplify(er + Vr - (rc + rde)) == 0 and sp.simplify(-Vr - w*rde) == 0
print('Reconstruction : V = −w ρ_DE, ε = ρ_c + (1+w) ρ_DE ⇒ ε + V = ρ_c + ρ_DE, p = w ρ_DE (vérifié).')
# cohérence : si ρ_c ∝ a⁻³ et ρ_DE obéit à sa conservation, ε obéit à ε̇ + 3Hε = −V̇
A = sp.Function('A')(t)                         # ρ_DE(t)
W = sp.Function('W')(t)                         # w(t)
Hs = sp.Function('Hs')(t)                       # H(t)
rcs = sp.symbols('c0')/a**3
cons_de = {d(A): -3*Hs*(1 + W)*A}
er_t = rcs + (1 + W)*A
lhs = (d(er_t) + 3*Hs*er_t + d(-W*A)).subs(cons_de).subs(d(a), Hs*a)
assert sp.simplify(lhs) == 0
print('   et ε̇ + 3Hε + V̇ = 0 est automatiquement satisfaite (vérifié) : toute histoire H(z) est reproductible.')
print('D2 OK')
