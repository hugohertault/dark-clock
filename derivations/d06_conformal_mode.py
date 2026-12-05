"""D6. Le mode conforme de la métrique : signe « fantôme » et lien trace ↔ secteur sombre.

(a) Pour g = Ω² η (métrique conformément plate), √−g R = −6 Ω □_η Ω (identité exacte en 4D).
    Après intégration par parties : ∫ √−g R/2 = ∫ 3 η^{μν} ∂_μΩ ∂_νΩ = ∫ (−3 Ω̇² + 3 (∇Ω)²).
    Avec χ = √6 Ω : L = +½ η^{μν}∂χ∂χ, le signe OPPOSÉ d'un scalaire ordinaire (L = −½ η^{μν}∂χ∂χ).
    Le mode conforme est un « fantôme » (Gibbons, Hawking, Perry 1978).
(b) Équations des deux constructions qui « libèrent » le mode conforme :
    - unimodulaire (√−g fixé)   : seule la partie sans trace est imposée ⇒ la trace revient comme
      une CONSTANTE d'intégration Λ (D4) ;
    - mimétique (Ω² = −g̃^{αβ}∂φ∂φ) : G_μν = T_μν + (G − T) u_μ u_ν  avec u = −∂φ ;
      la trace libérée devient une FONCTION ε = −(G − T) transportée le long de u : une poussière.
    On vérifie ici en FLRW que ε = G_00 − T_00 et que sa conservation est celle d'une poussière
    (V = 0) : la matière noire mimétique est la trace des équations d'Einstein que le mode conforme
    n'impose plus.
"""
import sympy as sp

x = sp.symbols('t X Y Z')
Om = sp.Function('Omega')(*x)
g = sp.diag(-Om**2, Om**2, Om**2, Om**2)
gi = g.inv()
n = 4


def christoffel(g, gi):
    return [[[sum(gi[l, s]*(sp.diff(g[s, m], x[k]) + sp.diff(g[s, k], x[m]) - sp.diff(g[m, k], x[s]))
                  for s in range(n))/2 for k in range(n)] for m in range(n)] for l in range(n)]


G_ = christoffel(g, gi)


def ricci(G_):
    R = sp.zeros(n, n)
    for m in range(n):
        for k in range(n):
            R[m, k] = sp.simplify(sum(sp.diff(G_[l][m][k], x[l]) - sp.diff(G_[l][m][l], x[k]) +
                                      sum(G_[l][l][s]*G_[s][m][k] - G_[l][k][s]*G_[s][m][l] for s in range(n))
                                      for l in range(n)))
    return R


Ric = ricci(G_)
Rs = sp.simplify(sum(gi[m, k]*Ric[m, k] for m in range(n) for k in range(n)))
sqrtg = Om**4
box_eta = -sp.diff(Om, x[0], 2) + sum(sp.diff(Om, xi, 2) for xi in x[1:])
lhs = sp.simplify(sqrtg*Rs)
print('(a) √−g R + 6 Ω □_η Ω =', sp.simplify(lhs + 6*Om*box_eta))
assert sp.simplify(lhs + 6*Om*box_eta) == 0
# intégration par parties : −3 Ω □Ω = +3 η^{μν}∂Ω∂Ω + dérivée totale  ⇒ L_grav = ½√−g R ≃ 3 η^{μν}∂_μΩ∂_νΩ
kin_t = 3*(-1)*sp.diff(Om, x[0])**2        # 3 η^{00} Ω̇² = −3 Ω̇²
print('    L_grav ⊃ 3 η^{μν}∂μΩ∂νΩ = −3 Ω̇² + 3 (∇Ω)² :')
print('    signe de Ω̇² négatif, alors qu\'un scalaire ordinaire a L = −½η^{μν}∂χ∂χ = +½χ̇² − ½(∇χ)².')
print('    ⇒ le mode conforme a une énergie cinétique négative (fantôme conforme).')

# (b) mimétique en FLRW : G_00 − T_00 = ε et conservation de la poussière
t = sp.symbols('t'); a = sp.Function('a')(t); rm = sp.Function('rho_m')(t)
H = sp.diff(a, t)/a
G00 = 3*H**2                                   # 8πG = 1
eps = G00 - rm                                 # trace libérée (V = 0)
dot_eps = sp.diff(eps, t).subs(sp.diff(rm, t), -3*H*rm)
# équation spatiale sans pression de ε : 2ä/a + H² = 0 (si ρ_m sans pression, V = 0)
acc = {sp.diff(a, t, 2): -a*H**2/2}
cons = sp.simplify((dot_eps + 3*H*eps).subs(acc))
print('(b) ε ≡ G_00 − T_00 ; ε̇ + 3Hε (avec l\'équation spatiale) =', cons)
assert cons == 0
print('    ⇒ la trace libérée se dilue en a⁻³ : c\'est une poussière, la « matière noire » mimétique.')
print('D6 OK')
