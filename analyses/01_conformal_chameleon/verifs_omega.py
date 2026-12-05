import sympy as sp, numpy as np
# 1) FLRW conformal decomposition: g = a(eta)^2 eta_{mn}
eta=sp.symbols('eta'); a=sp.Function('a')(eta)
x,y,z=sp.symbols('x y z'); X=[eta,x,y,z]
g=sp.diag(-a**2,a**2,a**2,a**2); gi=g.inv()
def Gam(l,m,n): return sum(gi[l,k]*(sp.diff(g[k,m],X[n])+sp.diff(g[k,n],X[m])-sp.diff(g[m,n],X[k]))/2 for k in range(4))
G=[[[sp.simplify(Gam(l,m,n)) for n in range(4)] for m in range(4)] for l in range(4)]
def Ric(m,n): return sp.simplify(sum(sp.diff(G[l][m][n],X[l])-sp.diff(G[l][m][l],X[n])+sum(G[l][k][l]*G[k][m][n]-G[l][k][n]*G[k][m][l] for k in range(4)) for l in range(4)))
R=sp.simplify(sum(gi[m,n]*Ric(m,n) for m in range(4) for n in range(4)))
dens=sp.simplify(sp.sqrt(a**8)*R)
print("sqrt(-g) R =",dens)          # expect 6 a a''
# integrate by parts: 6 a a'' = d(6 a a') - 6 a'^2  -> L_grav ~ -6 a'^2 ; scalar field L = +1/2 phi'^2 (same eta-frame) -> opposite sign
print("Formule: sqrt(-ghat)*6*ghat^{00}(a')^2 =", -6*sp.diff(a,eta)**2)
# 2) Sorkin
lP=1.616e-35; c=2.998e8; H0=67.4e3/3.086e22; tP=5.39e-44
t0=13.8e9*3.156e7
V=(c*t0)**4  # rough 4-volume of past cone ~ t0^4 (in m^4)
N=V/lP**4
print("N = V/lP^4 = %.2e, 1/sqrt(N) = %.2e"%(N,N**-0.5))
# Lambda in Planck units observed:
Lam=1.1e-52 # m^-2
print("Lambda_obs * lP^2 = %.2e"%(Lam*lP**2))
# 3) erebons
MP=2.18e-8 # kg
rho_c=3*H0**2/(8*np.pi*6.674e-11); rho_dm=0.26*rho_c
n=rho_dm/MP
print("rho_DM = %.2e kg/m3, n_erebon = %.2e per m3 = %.2f per km^3"%(rho_dm,n,n*1e9))
for tau in [1e10,1e11,2.46e11]:
    print("tau=%.0e yr: fraction decayed by today = %.3f"%(tau,1-np.exp(-13.8e9/tau)))
# 4) Bruit de Sorkin applique localement : rho ~ 1/sqrt(L^3 T) (unites de Planck)
# rapport a la valeur globale (L ~ T ~ t0) :
t0_Mpc=4300.0
for L in [1,10,100]:
    print("L=%4d Mpc : delta rho / rho_Lambda ~ (t0/L)^(3/2) = %.1e"%(L,(t0_Mpc/L)**1.5))
