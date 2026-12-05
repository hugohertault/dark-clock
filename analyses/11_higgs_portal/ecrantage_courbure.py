"""Ordres de grandeur : couplage de m_e à R, à □φ (mimétique, = θ = 3H cosmologique), et coût en terme γ effectif."""
import numpy as np
h=0.683; Om=0.304; Or=9.0e-5; OL=1-Om-Or
E=lambda z: np.sqrt(Om*(1+z)**3+Or*(1+z)**4+OL)
H0_kms=100*h; H0_GeV=2.133e-42*h; MP2=(2.435e18)**2   # masse de Planck réduite au carré
d_rec=0.008; borne_q=3e-7       # Δm_e/m_e visé à z=1100 ; |Δμ/μ| à z=0.89 (2σ)
# 1) Ricci : R = 8πG(ρ - 3p) ; rapport R(nuage)/R(cosmo, z=1100) = ρ_nuage/ρ_m(1100) (rayonnement : p = ρ/3 ne contribue pas)
rc=1.878e-29*h**2; rho_rec=rc*Om*1101**3
for n in [1e2,1e3,1e4]:
    print('Ricci : nuage n(H2)=%.0e cm^-3 -> R_nuage/R_rec = %.2f'%(n,2*1.6726e-24*n/rho_rec))
print('Ricci : Terre -> R/R_rec = %.1e'%(5.5/rho_rec))
# 2) □φ = θ : cosmique 3H ; galaxies liées : θ ≈ 0 en moyenne ; flux d'accrétion θ ~ 3 v/r
th_rec=3*H0_kms*E(1100); th_089=3*H0_kms*E(0.89); th_0=3*H0_kms
th_inf=3*200/0.010   # 200 km/s sur 10 kpc, en km/s/Mpc
print('θ(1100)=%.2e, θ(0.89)=%.2e, θ(0)=%.2e, accrétion galactique ~%.1e km/s/Mpc'%(th_rec,th_089,th_0,th_inf))
for n in [1,2,3]:
    r=lambda th:(th/th_rec)**n*d_rec
    print(' n=%d : δ(cosmique z=0.89)=%.1e  δ(flux d accrétion)=%.1e  δ(aujourd hui)=%.1e  borne %.0e'%(n,r(th_089),r(th_inf),r(th_0),borne_q))
# 3) coût : un terme F(□φ) = -ΔV(□φ) équivaut à γ_eff ~ ΔV / (M_P^2 (□φ)^2) (normalisation de Chamseddine-Mukhanov-Vikman)
box=3*H0_GeV*E(1100)
for nom,dV in [('vev (V_EW)',4*d_rec*1.1888e8),('Yukawa (point zéro électron)',(5.11e-4)**4/(16*np.pi**2)*d_rec)]:
    print('γ_eff via %s : %.1e   (Lyman-α : γ < 2e-9 ; stabilité : γ < 2/3)'%(nom,dV/(MP2*box**2)))
