import sympy as sp

# 1) Ricci scalar of g = e^{2w} eta (4D, signature -+++), check R = -6 e^{-2w} (box w + (dw)^2)
t, x, y, z = sp.symbols('t x y z')
X = [t, x, y, z]
w = sp.Function('w')(t, x)
eta = sp.diag(-1, 1, 1, 1)
g = sp.exp(2*w)*eta
gi = g.inv()
n = 4
Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(n))/2
         for c in range(n)] for b in range(n)] for a in range(n)]
def Ric(b, c):
    return sum(sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c])
               + sum(Gam[a][a][d]*Gam[d][b][c] - Gam[a][c][d]*Gam[d][b][a] for d in range(n)) for a in range(n))
R = sp.simplify(sum(gi[b, c]*Ric(b, c) for b in range(n) for c in range(n)))
boxw = -sp.diff(w, t, 2) + sp.diff(w, x, 2)
dw2 = -sp.diff(w, t)**2 + sp.diff(w, x)**2
print("R - [-6 e^{-2w}(box w + (dw)^2)] =", sp.simplify(R - (-6*sp.exp(-2*w)*(boxw + dw2))))

# Conformal mode Lagrangian of pure GR: sqrt(-g) M^2/2 R with g = e^{2w} eta
L = sp.exp(4*w)*R/2   # M_p = 1
# integrate by parts the second-derivative term: e^{2w} box w -> -2 e^{2w}(dw)^2
L_ibp = sp.expand(sp.simplify(L)).subs({sp.diff(w, t, 2): 0, sp.diff(w, x, 2): 0}) \
        + (-3)*sp.exp(2*w)*(-2*dw2)
print("L_conformal-mode (after IBP) =", sp.simplify(L_ibp), " -> healthy would be -(1/2)(dphi)^2")

# 2) Brans-Dicke -> Einstein frame kinetic coefficient
om, chi = sp.symbols('omega chi', positive=True)
# Known result: K = (2 omega + 3)/(4 chi^2) * (dchi)^2 in L = -(1/2) K-like convention with M=1:
# L_E = R/2 - (2w+3)/(4 chi^2)(dchi)^2 ; check via the conformal formula with Omega^2 = chi (Jordan->Einstein)
s = sp.symbols('s')  # s = ln chi
# Jordan: chi R~ - (omega/chi)(dchi)^2 , g~ = chi^{-1} g  =>  R~ = chi[R + 3 box s - (3/2)(ds)^2]
# sqrt(-g~) = chi^{-2} sqrt(-g)
# => sqrt(-g)[ R + 3 box s - (3/2)(ds)^2 - omega (ds)^2 ]  (box term is total derivative)
coef = -(sp.Rational(3, 2) + om)
print("Einstein-frame kinetic coeff of (d ln chi)^2 (times 2 for M^2/2 R norm):", coef,
      "-> ghost-free iff 2 omega + 3 > 0")
beta = sp.symbols('beta', positive=True)
print("relation beta^2 = 1/(2(2omega+3)) ; f(R) omega=0 -> beta =", sp.sqrt(sp.Rational(1, 2*3)))

# 3) Chameleon effective potential, Ratra-Peebles
phi, Mm, rho, Mp, nn = sp.symbols('phi M rho M_p n', positive=True)
V = Mm**(4+nn)/phi**nn
Veff = V + rho*sp.exp(beta*phi/Mp)
# leading order exp ~ 1 + beta phi/Mp
Veff1 = V + rho*(1+beta*phi/Mp)
phimin = sp.solve(sp.diff(Veff1, phi), phi)[0]
m2 = sp.simplify(sp.diff(Veff1, phi, 2).subs(phi, phimin))
print("phi_min =", sp.simplify(phimin))
print("m_eff^2 =", m2)
print("d ln m^2 / d ln rho =", sp.simplify(sp.diff(sp.log(m2), rho)*rho))
# energy density of static field relative to matter
rat = sp.simplify((V.subs(phi, phimin) + rho*beta*phimin/Mp)/rho)
print("rho_phi/rho (static) =", rat, "  = (n+1)/n * beta*phi_min/M_p")
# Symmetron
mu, lam, Ms = sp.symbols('mu lambda M_s', positive=True)
Vs = -mu**2*phi**2/2 + lam*phi**4/4 + rho*phi**2/(2*Ms**2)
print("symmetron m^2 (rho>rho*) at phi=0:", sp.diff(Vs, phi, 2).subs(phi, 0))
