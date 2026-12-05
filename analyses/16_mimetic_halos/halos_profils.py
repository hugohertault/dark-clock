"""Ce que chaque régularisation des caustiques prédit pour le centre des halos, comparé aux données.

Pour des halos NFW de masse M (concentration de Dutton & Macciò 2014, z = 0), on calcule :
  * γ(□φ)², même en lui accordant le comportement d'un gaz de vitesse du son c_s (hypothèse la plus
    favorable) : la pression ne compte que là où v_c(r) < c_s. Dans la cuspide NFW, v_c² = 2πGρ_s r_s r,
    donc r_p = c_s² / (2πG ρ_s r_s) ;
  * courbure limite f(□φ) (Chamseddine–Mukhanov) : |□φ| ≤ χ_m ⇔ densité maximale universelle ρ_max ;
    le cœur commence où ρ_NFW = ρ_max, soit r_c ≈ ρ_s r_s / ρ_max (cuspide en 1/r), et ρ₀ = ρ_max partout ;
  * multi-flux / N champs mimétiques : profil de la matière noire froide (NFW), pas de cœur ;
  * complétion « scalaire complexe » (Babichev–Ramazanov) = matière noire floue : soliton
    r_c = 1,6 kpc (10⁻²² eV/m) (M/10⁹ M☉)^(-1/3) (Schive et al. 2014) ;
  * pour comparaison, matière noire auto-interagissante : r₁ où ρ(r) ⟨v⟩ (σ/m) t_âge = 1.
Données : relation de Donato et al. 2009, ρ₀ r₀ = 140 (+80 −30) M☉/pc², r₀ de 0,3 à 30 kpc.
"""
from darkboson.paths import res as rpath
import numpy as np, json
from scipy.optimize import brentq

G = 4.3009e-3            # pc (km/s)² / M☉
h = 0.6766
rho_c = 2.775e11 * h**2 / 1e18   # M☉/pc³
mfun = lambda c: np.log(1 + c) - c / (1 + c)

def nfw(M):
    c = 10**(0.905 - 0.101 * np.log10(M * h / 1e12))          # Dutton & Macciò 2014, M200c
    R200 = (3 * M / (4 * np.pi * 200 * rho_c))**(1 / 3)       # pc
    rs = R200 / c; rhos = M / (4 * np.pi * rs**3 * mfun(c))
    vmax = np.sqrt(G * M / R200 * 0.2162 * c / mfun(c))
    return dict(c=c, R200=R200, rs=rs, rhos=rhos, Sig=rhos * rs, vmax=vmax)

Ms = [1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15]
out = dict(halos=[])
cs_vals = [2.1, 3.0, 9.5]          # km/s : γ = 1e-10, 2e-10, 2e-9
rho_max_vals = [0.1, 0.01]         # M☉/pc³
for M in Ms:
    H = nfw(M)
    row = dict(M=M, c=H['c'], r_s_kpc=H['rs'] / 1e3, Sigma_s=H['Sig'], v_max=H['vmax'])
    row['gamma_r_p_pc'] = {str(cs): cs**2 / (2 * np.pi * G * H['Sig']) for cs in cs_vals}
    row['courbure_limite_r_c_kpc'] = {str(rm): H['Sig'] / rm / 1e3 for rm in rho_max_vals}
    row['courbure_limite_rho0'] = {str(rm): rm for rm in rho_max_vals}
    row['floue_r_c_kpc'] = {str(m): 1.6 * (1e-22 / m) * (M / 1e9)**(-1 / 3) for m in [1e-22, 2e-21, 2e-20]}
    # SIDM, σ/m = 1 et 0,1 cm²/g ; 1 cm²/g = 4,79e-4 pc²/M☉ ; t_âge = 10 Gyr ; ⟨v⟩ = (4/√π) σ_v, σ_v ≈ v_max/√2
    t_age = 10e3 / 0.9778
    vrel = 4 / np.sqrt(np.pi) * H['vmax'] / np.sqrt(2)
    sid = {}
    for sm in [1.0, 0.1]:
        rate = lambda r: H['rhos'] / ((r / H['rs']) * (1 + r / H['rs'])**2) * vrel * sm * 4.79e-4 * t_age - 1
        try: sid[str(sm)] = brentq(rate, 1e-4 * H['rs'], 50 * H['rs']) / 1e3
        except ValueError: sid[str(sm)] = None
    row['sidm_r1_kpc'] = sid
    out['halos'].append(row)

print(f"{'M [M☉]':>8} {'c':>5} {'r_s kpc':>8} {'Σ_s M☉/pc²':>10} {'v_max':>6} | γ: r_p(pc) c_s=2,1/3/9,5 | f(□φ): r_c kpc (ρ_max=0,1/0,01) | floue r_c kpc (m=1e-22/2e-21/2e-20) | SIDM r₁ kpc (1/0,1 cm²/g)")
for r in out['halos']:
    g = r['gamma_r_p_pc']; cl = r['courbure_limite_r_c_kpc']; fl = r['floue_r_c_kpc']; sd = r['sidm_r1_kpc']
    print(f"{r['M']:8.0e} {r['c']:5.1f} {r['r_s_kpc']:8.2f} {r['Sigma_s']:10.0f} {r['v_max']:6.0f} | "
          f"{g['2.1']:5.2f} {g['3.0']:5.2f} {g['9.5']:6.1f} | {cl['0.1']:6.2f} {cl['0.01']:7.1f} | "
          f"{fl['1e-22']:6.2f} {fl['2e-21']:6.3f} {fl['2e-20']:7.4f} | {sd['1.0']} {sd['0.1']}")

# Donato : ρ₀ = 140/r₀ ; courbure limite : ρ₀ = ρ_max constant
don = {str(r0): 140 / (r0 * 1e3) for r0 in [0.3, 1, 3, 10, 30]}
out['donato_rho0_Msun_pc3'] = don
print('Donato et al. 2009 : ρ₀ [M☉/pc³] pour r₀ = 0,3 / 1 / 3 / 10 / 30 kpc :', {k: '%.1e' % v for k, v in don.items()})
# accélération associée à la densité de surface universelle, comparée à cH₀
Sig_SI = 140 * 1.989e30 / 3.0857e16**2
g0 = 2 * np.pi * 6.674e-11 * Sig_SI
cH0 = 2.998e8 * h * 100 / 3.0857e19
out['acceleration_2piGSigma0'] = g0; out['cH0'] = cH0
print(f'2πGΣ₀ = {g0:.2e} m/s² ; cH₀ = {cH0:.2e} m/s² ; rapport = {g0 / cH0:.3f} (≈ 1/{cH0 / g0:.1f})')
json.dump(out, open(rpath('halos_profils.json'), 'w'), indent=1, ensure_ascii=False)
