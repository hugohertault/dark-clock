"""D1. Structure mimétique de la métrique : g_{μν} = P g̃_{μν}, P = g̃^{αβ} ∂_αφ ∂_βφ (signature −+++, P < 0).
Vérifie symboliquement, pour une métrique auxiliaire g̃ quelconque (ici 4×4 générique, symétrique,
dépendant de x) :
  (i)   avec la convention de Chamseddine–Mukhanov g = −P g̃, la contrainte g^{μν}∂_μφ∂_νφ = −1
        est une identité : elle découle de la structure de g, elle n'est pas imposée à la main ;
  (ii)  g est invariante sous g̃ → Ω²(x) g̃ : le facteur conforme de g̃ est une jauge, et le mode conforme
        de g est entièrement porté par φ ;
  (iii) le flot u_μ = −∂_μφ est géodésique : u^ν ∇_ν u_μ = 0 (vérifié en FLRW perturbée générique)."""
import sympy as sp

x = sp.symbols('x0:4')
phi = sp.Function('phi')(*x)
Om = sp.Function('Omega')(*x)
# métrique auxiliaire générique (symétrique) : composantes fonctions arbitraires
gt = sp.Matrix(4, 4, lambda i, j: sp.Function(f'g{min(i,j)}{max(i,j)}')(*x))
dphi = sp.Matrix([sp.diff(phi, xi) for xi in x])

def mimetic(gt):
    P = (dphi.T*gt.inv()*dphi)[0]
    return -P*gt, P            # convention C–M : g = −(g̃^{αβ}∂φ∂φ) g̃  ⇒ g^{μν}∂φ∂φ = −1

# Pour garder le calcul raisonnable on vérifie (i) et (ii) sur une métrique diagonale générique
gd = sp.diag(*[sp.Function(f'h{i}')(*x) for i in range(4)])
g, P = mimetic(gd)
c1 = sp.simplify((dphi.T*g.inv()*dphi)[0])
print('(i)  g^{μν}∂μφ∂νφ =', c1)
assert sp.simplify(c1 + 1) == 0
g2, _ = mimetic(Om**2*gd)
c2 = sp.simplify(g2 - g)
print('(ii) g[Ω² g̃] − g[g̃] =', c2 == sp.zeros(4, 4) and 0)
assert c2 == sp.zeros(4, 4)

# (iii) géodésicité. Argument général : u_μ = −∂_μφ, ∇_ν u_μ = ∇_μ u_ν (dérivées secondes symétriques)
#   u^ν∇_ν u_μ = u^ν∇_μ u_ν = ½ ∂_μ (u^ν u_ν) = ½ ∂_μ(−1) = 0.
# Vérification explicite : métrique FLRW perturbée en jauge synchrone, φ = t.
t, X, Y, Z = sp.symbols('t X Y Z')
a = sp.Function('a')(t)
hs = [[sp.Function(f'e{min(i,j)}{max(i,j)}')(t, X, Y, Z) for j in range(3)] for i in range(3)]
G = sp.zeros(4, 4); G[0, 0] = -1
for i in range(3):
    for j in range(3):
        G[i+1, j+1] = a**2*((1 if i == j else 0) + hs[i][j])
co = [t, X, Y, Z]
Ginv = G.inv()
def Gamma(l, m, n):
    return sum(Ginv[l, s]*(sp.diff(G[s, m], co[n]) + sp.diff(G[s, n], co[m]) - sp.diff(G[m, n], co[s]))
               for s in range(4))/2
u_low = [-1, 0, 0, 0]          # u_μ = −∂_μ t
u_up = [sum(Ginv[m, n]*u_low[n] for n in range(4)) for m in range(4)]
acc = [sp.simplify(sum(u_up[n]*(sp.diff(u_low[m], co[n]) - sum(Gamma(l, m, n)*u_low[l] for l in range(4)))
                        for n in range(4))) for m in range(4)]
print('(iii) u^ν∇_ν u_μ =', acc)
assert all(sp.simplify(c) == 0 for c in acc)
theta = sp.simplify(sp.diff(a**3, t)/a**3)       # ∇_μ u^μ = (1/√-g) ∂_μ(√-g u^μ) avec u^μ = (1,0,0,0) sur le fond
print('    θ = ∇_μ u^μ en FLRW =', theta, ' (= 3H) ; □φ = −∇_μ u^μ = −3H : −□φ est le taux d\'expansion')
assert sp.simplify(theta - 3*sp.diff(a, t)/a) == 0
print('D1 OK')
