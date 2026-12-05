"""D3. Perturbations linéaires du boson mimétique (échelles sous l'horizon), jauge synchrone comobile.

Le flot u_μ = −∂_μφ est géodésique et irrotationnel (D1). On choisit la jauge où φ = t partout
(δφ = 0) : c'est la jauge synchrone comobile avec la poussière mimétique. Comme V = V(φ), δV = 0 :
la part « énergie noire » du boson est strictement homogène, et toute l'inhomogénéité est dans ε.

Équations covariantes (8πG = 1), dérivée le long du flot notée ˙, θ = ∇_μ u^μ (= □φ au signe près) :
  (C)  ε̇ + θ ε = −V̇                          (équation de φ, D2, forme locale)
  (Rb) ρ̇_b + θ_b ρ_b = 0                     (baryons, sans pression après le découplage)
  (R)  θ̇ + θ²/3 + σ² = −½ Σ(ρ_i + 3p_i)      (Raychaudhuri, flot géodésique sans vorticité)
Avec ρ+3p = ε + ρ_b + V − 3V = ε + ρ_b − 2V. On linéarise autour du fond θ̄ = 3H, σ² = O(δ²),
et on suppose que les baryons suivent le même flot après le découplage (θ_b = θ).
Résultat :
  δ̇_c = −δθ + Γ δ_c ,  Γ = V̇/ε̄
  δ̇_b = −δθ
  δθ̇ + 2H δθ = −½ (ε̄ δ_c + ρ̄_b δ_b)   (= −4πG δρ en unités usuelles)
Si V croît (Γ > 0, la poussière cède de l'énergie au potentiel) le contraste δ_c est amplifié ;
si V décroît, la poussière ajoutée uniformément dilue δ_c mais pas δρ = ε̄ δ_c.
"""
import sympy as sp

t, k = sp.symbols('t kappa')     # κ : paramètre d'ordre de la perturbation
H, eb, rbb, Vf = [sp.Function(n)(t) for n in ['H', 'epsbar', 'rhobbar', 'V']]
dc, db, dth = [sp.Function(n)(t) for n in ['delta_c', 'delta_b', 'deltatheta']]
d = lambda f: sp.diff(f, t)

# fond : ε̄˙ = −3Hε̄ − V̇ ; ρ̄_b˙ = −3Hρ̄_b ; Ḣ + H² = −(ε̄ + ρ̄_b − 2V)/6  (Raychaudhuri du fond)
bg = {d(eb): -3*H*eb - d(Vf), d(rbb): -3*H*rbb, d(H): -(eb + rbb - 2*Vf)/6 - H**2}

eps = eb*(1 + k*dc)
rhob = rbb*(1 + k*db)
theta = 3*H + k*dth

C = d(eps) + theta*eps + d(Vf)                 # (C) : δV = 0 en jauge δφ = 0
Rb = d(rhob) + theta*rhob
R = d(theta) + theta**2/3 + (eps + rhob - 2*Vf)/2


def first_order(expr):
    e = sp.expand(expr.subs(bg))
    e = sp.expand(e.subs(bg))
    assert sp.simplify(e.coeff(k, 0)) == 0, 'le fond doit être solution'
    return sp.simplify(e.coeff(k, 1))


C1 = first_order(C)
Rb1 = first_order(Rb)
R1 = first_order(R)
sol_c = sp.solve(C1, d(dc))[0]
sol_b = sp.solve(Rb1, d(db))[0]
sol_th = sp.solve(R1, d(dth))[0]
print('δ̇_c  =', sp.simplify(sol_c))
print('δ̇_b  =', sp.simplify(sol_b))
print('δθ̇   =', sp.simplify(sol_th))
assert sp.simplify(sol_c - (-dth + d(Vf)/eb*dc)) == 0
assert sp.simplify(sol_b + dth) == 0
assert sp.simplify(sol_th - (-2*H*dth - (eb*dc + rbb*db)/2)) == 0
print('⇒ δ̇_c = −δθ + (V̇/ε̄) δ_c ;  δ̇_b = −δθ ;  δθ̇ + 2Hδθ = −½(ε̄δ_c + ρ̄_bδ_b)   (vérifié)')

# Conséquence : δρ_c = ε̄ δ_c obéit à une équation où V̇ disparaît
drc = eb*dc
ddrc = sp.simplify(d(drc).subs(d(dc), sol_c).subs(bg))
print('d(ε̄δ_c)/dt =', ddrc, ' : le contraste absolu δρ ne voit pas l\'échange d\'énergie')
assert sp.simplify(ddrc - (-3*H*eb*dc - eb*dth)) == 0
print('   ⇒ d(a³δρ_c)/dt = −a³ ε̄ δθ : V̇ disparaît explicitement. L\'échange d\'énergie n\'agit sur δρ')
print('     que via ε̄ (au lieu de ρ̄_c ∝ a⁻³) devant δθ, donc seulement aux époques où ε̄ ≠ ρ̄_c (z ≲ 1).')
print('     D\'où des lentilles (δρ) quasi identiques à ΛCDM/w0wa : « dégénérescence sombre » (Kunz 2009).')
print('D3 OK')
