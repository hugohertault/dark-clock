"""Constantes cosmologiques communes. Unités : Mpc, c = 1.
H [1/Mpc] = h / C, avec C = c/(100 km/s) en Mpc. Les densités sont écrites « en unités de H² »
(8πG/3 absorbé) : H² = Σ ρ_i, ρ_i = ω_i a^{-3(1+w)} / C²."""
C = 2997.92458            # c / (100 km/s/Mpc), en Mpc
TCMB = 2.7255             # K
NEFF = 3.044
OMG = 2.4728e-5*(TCMB/2.7255)**4   # ω_γ
OMR = OMG*(1 + 0.2271*NEFF)        # ω_r (photons + neutrinos sans masse)
OB = 0.02236                       # ω_b (prior Planck 2018)
