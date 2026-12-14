"""Paper figures, built only from results/*.json (plus a small Sorkin simulation for figure 4).
Output: figures/*.pdf and figures/*.png."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from darkclock.paths import res, FIGURES

os.makedirs(FIGURES, exist_ok=True)
# validated categorical palette (fixed order) + text inks
S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                     'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
L = lambda n: json.load(open(res(n)))


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIGURES, f'{name}.{ext}'))
    plt.close(fig)
    print('figure', name)


# ---------- F1: mimetic reconstruction of the CPL fit
r = L('recon_mimetic.json')['curve']
z = np.array(r['z'])
fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.7))
ax[0].plot(z, r['V_over_rhocrit0'], color=S[0])
ax[0].set_ylabel('V / ρ_crit,0'); ax[0].set_title('a) potential (dark energy)', fontsize=9, loc='left')
ax[1].plot(z, r['eps_over_rhoc_std'], color=S[1])
ax[1].axhline(1, color=INK2, lw=0.8, ls='--')
ax[1].set_ylabel('ε / reference ρ_c'); ax[1].set_title('b) dust (dark matter)', fontsize=9, loc='left')
for k in (0, 1):
    ax[k].axvline(0.783, color=INK2, lw=0.8, ls=':')
ax[0].text(0.85, 0.6, 'max of V\nz = 0.78', color=INK2, fontsize=7)
ax[2].plot(z, r['w_DE'], color=S[2], label='dark energy alone (CPL)')
ax[2].plot(z, r['w_dark_total'], color=S[6], label='total dark fluid (dark clock)')
ax[2].axhline(-1, color=INK2, lw=0.8, ls='--'); ax[2].axvline(0.367, color=INK2, lw=0.8, ls=':'); ax[2].text(2.0, -1.04, 'w = −1', color=INK2, fontsize=7, va='top')
ax[2].set_ylabel('w'); ax[2].set_title('c) no phantom', fontsize=9, loc='left'); ax[2].legend(fontsize=6.5, loc='center right')
for k in range(3):
    ax[k].set_xlabel('z'); ax[k].set_xlim(0, 3)
fig.suptitle('Mimetic reconstruction of our best-fitting CPL background', fontsize=9, x=0.01, ha='left')
fig.tight_layout()
save(fig, 'fig1_reconstruction_desi')

# ---------- F2: potential families
fm = L('fit_mimetic.json'); rc = L('recon_mimetic.json')
lab = {'nul': 'V = 0', 'masse': 'V = m²φ²/2',
       'const': 'V = V₀  (Λ)', 'puissance': 'V = V₀(φ/t₀)ⁿ', 'expo': 'V = V₀ exp(−φ/τ)'}
L0 = L('ref.json')['lcdm']['chi2']
rows = [(lab[k], fm[k]['chi2'] - L0) for k in lab]
rows.append(('V = 3α/φ²  (scale-free, best α)', fm['sans_echelle']['dchi2_min']))
rows.append(('V = V₀[1+cos(φ/f+θ)]', rc['cos']['chi2'] - L0))
rows.append(('reconstruction of the CPL fit', rc['recon_chi2'] - L0))
rows = sorted(rows, key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(6.0, 2.8))
y = np.arange(len(rows))
ax.barh(y, [v for _, v in rows], color=[S[0] if v <= 0.5 else S[7] for _, v in rows], height=0.6)
ax.set_xscale('symlog', linthresh=10); ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=7.5)
for yi, (_, v) in zip(y, rows):
    ax.text(v*(1.15 if v > 0 else 1.0) + (0.6 if v > 0 else -0.6), yi, (f'{v:+.1f}' if abs(v) >= 0.05 else '0'), va='center',
            ha='left' if v > 0 else 'right', fontsize=7, color=INK)
ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel('Δχ² relative to ΛCDM (symlog scale)')
ax.set_xlim(-60, 6e4); ax.grid(axis='y', visible=False)
save(fig, 'fig2_potentiels')

# ---------- F3: growth
g = L('growth_test.json')
RSD = [(0.15, 0.53, 0.16), (0.38, 0.500, 0.047), (0.51, 0.455, 0.039), (0.70, 0.448, 0.043), (0.85, 0.315, 0.095), (1.48, 0.462, 0.045)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
names = ['ΛCDM', 'w0wa (EN non couplée)', 'mimétique = DESI (w0wa)', 'mimétique cosinus']
EN = {'ΛCDM': 'ΛCDM', 'w0wa (EN non couplée)': 'CPL (uncoupled)', 'mimétique = DESI (w0wa)': 'mimetic reconstruction of CPL',
      'mimétique cosinus': 'cosine potential'}
for i, n in enumerate(names):
    zz = sorted(float(k) for k in g[n]['fs8']); ax[0].plot(zz, [g[n]['fs8'][str(k) if str(k) in g[n]['fs8'] else repr(k)] for k in zz],
                                                          color=S[i], marker='o', ms=3, label=EN.get(n, n))
ax[0].errorbar([r_[0] for r_ in RSD], [r_[1] for r_ in RSD], [r_[2] for r_ in RSD], fmt='s', ms=4, color=INK, lw=1,
               capsize=2, label='eBOSS DR16 (RSD)')
ax[0].set_xlabel('z'); ax[0].set_ylabel('fσ₈'); ax[0].legend(fontsize=6.5); ax[0].set_title('a) growth rate', fontsize=9, loc='left')
for i, (key, nm) in zip((2, 3), [('reconstruction / w0wa', 'reconstruction / CPL'), ('cosinus / jumeau', 'cosine / uncoupled twin')]):
    rat = g['ecarts'][key]['drho']; ks = sorted(rat, key=float)
    ax[1].plot([float(k) for k in ks], [1 + rat[k] for k in ks], color=S[i], marker='o', ms=4, label=nm)
ax[1].axhline(1, color=INK2, lw=0.8, ls='--')
ax[1].set_ylabel('δρ / δρ of the uncoupled twin'); ax[1].set_title('b) density contrast at fixed H(z)', fontsize=9, loc='left')
ax[1].set_ylim(0.97, 1.02); ax[1].set_xlabel('z'); ax[1].legend(fontsize=6.5)
save(fig, 'fig3_croissance')

# ---------- F4 : Sorkin
from darkclock.sorkin import sim_sorkin
from darkclock.constants import C, OMR, OB
lna, H, ok = sim_sorkin(0.1, 0.12, OB, nseed=60, N=4000, seed=3)
a = np.exp(lna); rho = ((0.12 + OB)*a**-3 + OMR*a**-4)/C**2
OL = 1 - rho[:, None]/H**2
zz = 1/a - 1; m = (zz < 1e4) & (zz > 0)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
good = np.where(ok)[0][:8]
for j, s in enumerate(good):
    ax[0].plot(zz[m], OL[m, s], color=S[0], lw=0.8, alpha=0.6, label='Sorkin realisations (α = 0.1)' if j == 0 else None)
h0, omc0 = L('ref.json')['lcdm']['x']
OLl = 1 - ((omc0 + OB)*a**-3 + OMR*a**-4)/((omc0 + OB)*a**-3 + OMR*a**-4 + h0**2 - omc0 - OB - OMR)
ax[0].plot(zz[m], OLl[m], color=S[1], label='ΛCDM')
ax[0].set_xscale('log'); ax[0].set_xlabel('z'); ax[0].set_ylabel('Ω_Λ(z)'); ax[0].legend(fontsize=7)
ax[0].set_title('a) Λ fluctuates at O(1) at all epochs', fontsize=9, loc='left'); ax[0].set_ylim(-1.2, 1.2)
fp = L('fit_p.json'); ps = [p for p in sorted(fp, key=float) if float(p) > 0]
ax[1].plot([float(p) for p in ps], [fp[p]['chi2'] - fp['0']['chi2'] for p in ps], color=S[0], marker='o', ms=4)
ax[1].set_yscale('log'); ax[1].set_xlabel('p  (Λ ∝ V^(−p) ; p = 1/2: Sorkin mean field)'); ax[1].set_ylabel('Δχ²')
ax[1].set_title('b) the mean-field version is excluded', fontsize=9, loc='left')
save(fig, 'fig4_sorkin')

# ---------- F5 : H0
hl = L('h0_late.json'); he = L('h0_early.json')
items = [('ΛCDM', hl['lcdm_True']['H0'], None), ('CPL', hl['w0wa_True']['H0'], None),
         ('late mimetic, free (4 nodes)', hl['noeuds_True']['H0'], None),
         ('early mimetic (best bump)', max(v['H0'] for k, v in he.items() if k.endswith('True')), None)]
fig, ax = plt.subplots(figsize=(6.0, 2.4))
ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color=S[7], alpha=0.15, lw=0); ax.text(73.04, len(items) - 0.4, 'SH0ES', ha='center', fontsize=7, color=INK)
for i, (n, v, e) in enumerate(items):
    ax.errorbar(v, i, xerr=e, fmt='o', color=S[0], ms=5, capsize=2)
    ax.text(v + 0.25, i + 0.18, f'{v:.1f}', fontsize=7, color=INK)
ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items], fontsize=7.5)
ax.set_xlabel('H₀ [km/s/Mpc] (SH0ES included in the fit)'); ax.set_xlim(67, 75); ax.grid(axis='y', visible=False)
save(fig, 'fig5_hubble')

# ---------- F6 : γ(□φ)², S8 et Lyman-α
cs = L('cs_s8.json'); gs = sorted((float(k) for k in cs if float(k) > 0))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].plot(gs, [cs[k]['S8'] for k in sorted((k for k in cs if float(k) > 0), key=float)], color=S[0], marker='o', ms=3)
ax[0].axhspan(0.789 - 0.012, 0.789 + 0.012, color=S[1], alpha=0.2, lw=0); ax[0].text(gs[0], 0.79, 'DES Y6', fontsize=7)
ax[0].set_xscale('log'); ax[0].set_xlabel('γ'); ax[0].set_ylabel('S₈'); ax[0].set_title('a) S₈ decreases…', fontsize=9, loc='left')
for j, kk in enumerate(['1', '3', '10']):
    ax[1].plot(gs, [cs[k]['P_supp_z3'][kk] for k in sorted((k for k in cs if float(k) > 0), key=float)], color=S[j], marker='o', ms=3, label=f'k = {kk} h/Mpc')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('γ'); ax[1].set_ylabel('linear P/P_ΛCDM at z = 3')
ax[1].legend(fontsize=7); ax[1].set_title('b) …but power on Lyman-α scales is erased', fontsize=9, loc='left')
save(fig, 'fig6_s8_lya')

# ---------- F7: clusters
mf = L('massfunc.json'); zs = sorted(mf, key=float)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for j, (M, nm) in enumerate([('1e+14', '10¹⁴'), ('3e+14', '3·10¹⁴'), ('1e+15', '10¹⁵')]):
    ax.plot([float(z_) for z_ in zs], [mf[z_][f'mim_sur_w0wa_M{M}'] for z_ in zs], color=S[j], marker='o', ms=4, label=f'M > {nm}')
    ax.plot([float(z_) for z_ in zs], [mf[z_][f'cos_sur_jumeau_M{M}'] for z_ in zs], color=S[j], marker='s', ms=3.5, ls='--')
ax.plot([], [], color=INK2, label='reconstruction / CPL'); ax.plot([], [], color=INK2, ls='--', label='cosine / uncoupled twin')
ax.axhline(1, color=INK2, lw=0.8, ls='--'); ax.set_xlabel('z'); ax.set_ylabel('N(>M) / N of the uncoupled twin')
ax.set_ylim(0.93, 1.005); ax.legend(fontsize=6.5, loc='center left', bbox_to_anchor=(1.02, 0.5))
save(fig, 'fig7_amas')

# ---------- F8: inside halos (caustics and the growing γ cutoff)
cz = L('caustique_zeldovich.json')
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for j, (key, nm) in enumerate([('c_s = 0, k_max = 1e+02/Mpc', 'minimal, k_max = 10² /Mpc'),
                               ('c_s = 0, k_max = 1e+06/Mpc', 'minimal, k_max = 10⁶ /Mpc'),
                               ('c_s = 0, k_max = 1e+09/Mpc', 'minimal, k_max = 10⁹ /Mpc'),
                               ('γ = 1e-10 (c_s = 2.1 km/s)', 'γ = 10⁻¹⁰')]):
    zf = cz['cas'][key]['z_fraction_multiflux']; fr = sorted(zf, key=float)
    ax[0].plot([zf[f] for f in fr], [float(f) for f in fr], color=S[j], marker='o', ms=4, label=nm)
ax[0].set_xlabel('z'); ax[0].set_ylabel('first-crossing probability (Zel\'dovich)'); ax[0].set_yscale('log')
ax[0].set_title('a) when shell crossing starts', fontsize=9, loc='left'); ax[0].legend(fontsize=6.5)
for j, g_ in enumerate(['1e-11', '1e-10', '1e-09']):
    pz = cz['demi_mode'][g_]['par_z']; zz_ = sorted((z_ for z_ in pz if float(z_) <= 10), key=float)
    ax[1].plot([float(z_) for z_ in zz_], [pz[z_]['M_hm_Msun_h'] for z_ in zz_], color=S[j], marker='o', ms=3,
               label=f"γ = {dict(zip(['1e-11','1e-10','1e-09'],['10⁻¹¹','10⁻¹⁰','10⁻⁹']))[g_]}  (c_s = {cz['demi_mode'][g_]['c_s_km_s']:.1f} km/s)")
ax[1].axhline(3e7, color=S[7], lw=1, ls='--'); ax[1].text(10, 3.6e7, 'thermal-relic limit (applied at z ≈ 3–6)', fontsize=6.5, ha='right', color=INK)
ax[1].set_yscale('log'); ax[1].set_xlabel('z'); ax[1].set_ylabel('half-mode mass  M_hm  [M☉/h]')
ax[1].set_title('b) the γ cutoff grows with time', fontsize=9, loc='left'); ax[1].legend(fontsize=6.5, loc='lower left')
save(fig, 'fig8_halos')
