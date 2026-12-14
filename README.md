# The dark clock

**The mimetic conformal mode as a unified dark sector: construction, confrontation with DESI DR2, and limits**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://img.shields.io/badge/tests-16%20passing-brightgreen) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24877864.svg)](https://doi.org/10.5281/zenodo.24877864)
![data](https://img.shields.io/badge/data-DESI%20DR2%20%7C%20Pantheon%2B%20%7C%20Planck-orange)

Analysis code, archived outputs and symbolic checks for the paper by H. Hertault (2026), archived on Zenodo:
[doi:10.5281/zenodo.24877864](https://doi.org/10.5281/zenodo.24877864).

📄 **Paper:** [`paper/dark_clock.pdf`](paper/dark_clock.pdf) (source [`paper/dark_clock.tex`](paper/dark_clock.tex)) ·
🔁 **Reproduce:** [below](#reproduce) · 📊 **Results:** [table](#main-results-reproduced)

<p align="center">
  <img src="figures/fig1_reconstruction_desi.png" width="90%" alt="Mimetic reconstruction of the best-fitting CPL background">
  <br><em>Mimetic reconstruction of our best-fitting CPL background: the potential draws energy from the dust until
  z = 0.78, then returns it, and the total dark fluid never crosses w = −1.</em>
</p>

## The result in one paragraph

The "dark clock" is the mimetic field φ: the conformal factor of the metric becomes a constrained field
(g^{μν}∂_μφ∂_νφ = −1) that serves as a cosmic clock (φ = t). Its Lagrange multiplier gives a pressureless component, its
potential V(φ) a time-dependent vacuum term, and the two exchange energy. Against DESI DR2 BAO, Pantheon+ and Planck 2018
distance priors, a cosine potential improves χ² by 6.7 relative to flat ΛCDM with two extra parameters (uncoupled CPL:
8.5), and the total dark fluid never crosses w = −1. At a fixed expansion history the model stays within 1 % of its
uncoupled counterpart in fσ₈ and gives a few per cent fewer massive haloes. It is a single-stream description: the clock is
multivalued once shells cross. It explains neither the **value** of Λ (the potential contains it) nor the Hubble tension.

## Contributions

The mimetic framework, its "dust + potential" reading and the mimetic–unimodular link are known (Lim, Sawicki & Vikman 2010;
Chamseddine & Mukhanov 2013; Jiroušek, Shimada, Vikman & Yamaguchi 2022), as are the unified-fluid reading of the DESI
signal and its effect on halo abundance at z = 0 (Kou & Lewis 2026). The contributions of this repository are:

- fits of fixed potential families to DESI DR2 + Pantheon+ + Planck distance priors (cosine Δχ² = −6.7; the scale-free
  1/φ² is excluded);
- structure at fixed expansion, each mimetic background being compared with an uncoupled model that has the same H(z):
  fσ₈ within 1 %, and a cumulative halo abundance above 3·10¹⁴ M☉/h lower by 2.8–3.7 % (reconstruction of the CPL fit)
  and 1.3–2.5 % (cosine potential);
- the outer caustic of self-similar radial infall (0.36 r_ta ≈ 1.5 R200m), a comparison of published regularisations with
  halo-core data, and the growing γ cutoff with the indicative range γ ≲ 1–2·10⁻¹⁰ (c_s ≲ 3 km/s);
- global conditions linking Λ to the dust amplitude: none fixes Ω_Λ/Ω_m in a flat universe; with curvature any such
  relation must fix μ = Ω_Λ Ω_m²/|Ω_k|³ (Lake 2005), and values of order one are incompatible with the data; the anthropic
  distribution of Λ counted in clock time;
- negative results: mimetic Higgs portal and screening of m_e by □φ, and a catalogue of Sorkin everpresent-Λ variants
  against DESI DR2.

<p align="center">
  <img src="figures/fig7_amas.png" width="60%" alt="Halo abundance relative to the uncoupled twin">
  <br><em>Cumulative halo abundance relative to the uncoupled model with the same H(z).</em>
</p>

## Layout

```
darkclock/          shared Python package
  constants.py      constants and units (Mpc, c = 1)
  likelihood.py     DESI DR2 BAO + Pantheon+ + Planck 2018 CMB distance priors
  mimetic.py        mimetic background
  growth.py         linear perturbations of the mimetic fluid
  sorkin.py         Sorkin's fluctuating Λ, smoothing, unimodular diffusion
  fbm.py            exact fractional noise (Lamperti)
derivations/        verified symbolic derivations (sympy), d01 to d06
analyses/           one analysis per section of the paper
  00_reference                reference ΛCDM and CPL fits, robustness (ω_b, supernova sample)
  01_conformal_chameleon      conformal chameleon scalar (first model, excluded)
  02_sorkin_everpresent       Sorkin's Λ against DESI DR2
  03_continuum_smoothing      Λ ∝ V^{-p}, smoothed Sorkin, unimodular diffusion
  04_anticorrelated_noise     fractional noise (Hurst exponent H)
  05_field_mass_relaxation    field mass / relaxation time
  06_quadratic_energy         |δ| and quadratic noise energies
  07_mimetic_background       mimetic potentials, reconstruction of the CPL fit
  08_mimetic_growth_density   fσ₈, density contrast, S₈, density, curvature
  09_mimetic_clusters         spherical collapse with exchange, halo abundance at fixed H(z)
  10_hubble_tension           late H₀, early phase, γ(□φ)² term and S₈
  11_higgs_portal             Higgs portal, varying m_e, attractor, screening
  12_weyl_G                   Weyl rescaling, varying G
  13_lambda_global            global conditions between Λ and the mimetic dust
  14_lambda_quantum           quantum measures and observer selection in clock time
  15_lambda_curvature         curvature invariant μ
  16_mimetic_halos            caustics (self-similar infall, shells, Zel'dovich), regularisations, halo profiles, γ cutoff
  17_negative_well            negative potential well with CLASS + Planck-lite (supplementary, needs CLASS)
  18_fphi_R                   non-minimal coupling F(φ)R and H₀ (supplementary)
results/            JSON outputs of every analysis (plus the archive of the 4 December 2026 scans)
figures/            paper figures (make_figures.py)
paper/              LaTeX source and PDF
tests/              regression tests (pytest)
```

## Reproduce

```bash
pip install -e .                 # numpy, scipy, pandas, sympy, matplotlib
python data/fetch_data.py        # DESI DR2 BAO + Pantheon+ (≈ 35 MB)
pytest -q tests/                 # fast tests + symbolic derivations
./run_all.sh                     # deterministic analyses 00–16
./run_scans.sh 3                 # Monte Carlo scans, ≈ 2.8 million cosmologies
python analyses/compare_archive.py   # rerun scans vs archive (numerical and SHA-256)
python make_figures.py           # figures/
```

`run_all.sh` covers the analyses 00–16. The two supplementary analyses are run separately: `17_negative_well` needs CLASS v3
with `class_mim.patch` and `planck-lite-py` (paths at the top of `classlike.py`, then `python fits.py`); `18_fphi_R` needs
only the data directory set at the top of `fphi_r.py` (then `python fphi_r.py` and `python fphi_r_profil.py`).

Likelihood reference (reproduced to 10⁻² by `tests/`):

| Model | χ² | parameters |
|---|---|---|
| ΛCDM | 1422.03 | h = 0.6831, ω_c = 0.1197 |
| CPL (w₀w_a) | 1413.50 | w₀ = −0.849, w_a = −0.561 |

## Main results

Baseline: 1590 Pantheon+ light curves with z_HD > 0.01 (no Cepheid distances), ω_b fixed to 0.02236, massless neutrinos.

| Question | Result | Code |
|---|---|---|
| Does constant V give ΛCDM? | yes, χ² = 1422.01 | `07/fit_mimetic.py` |
| Can it reproduce the CPL fit? | by construction (χ² = 1413.50); the non-trivial part is ε > 0 throughout (minimum 0.955 ρ_c at z = 0.78) | `07/recon_mimetic.py` |
| Fixed potentials | cosine Δχ² = −6.67 for 2 extra parameters (CPL −8.52); V = 0: +10 276; scale-free 1/φ²: > +5·10³ for every α | `07/` |
| Robustness | cosine −5.8 to −6.9, CPL −7.3 to −8.8 when ω_b is freed or the 10 flagged light curves are removed | `00/robustesse.py` |
| Narrow Gaussian bump | Δχ² = −12.6 once resolved, on the boundary ε = 0: over-fitting, not used | `07/bump_check.py` |
| Growth at fixed H(z) | fσ₈ within 0.94 % of CPL (reconstruction), 0.66 % of its twin (cosine); δρ within 1.7 % | `08/growth_test.py` |
| Curvature | Ω_k = 0.0026 ± 0.0011 (ΛCDM), 0.0018 ± 0.0013 (CPL) | `08/curv.py` |
| Halo abundance at fixed H(z) | above 3·10¹⁴ M☉/h: −2.8 to −3.7 % (reconstruction / CPL), −1.3 to −2.5 % (cosine / twin), z = 0 to 1 | `09/` |
| Haloes | outer caustic of self-similar radial infall at 0.363 r_ta ≈ 1.5 R200m; no viable distinct core among published regularisations | `16/` |
| γ(□φ)² term | cutoff grows ×14 from z = 6 to 0; indicative range γ ≲ 1–2·10⁻¹⁰ | `16/caustique_zeldovich.py` |
| Global conditions on Λ | total dust amplitude unphysical in flat dust + Λ; sequestering, null action (Δχ² = +267), closed mass excluded; past-cone 4-volume tautological, full-diamond 4-volume infinite | `13/` |
| Quantum Λ / anthropic | flat prior gives ρ_Λ ≈ 10–30 × observed; observed Ω_Λ at the 3–7 % quantile | `14/` |
| Curvature invariant μ | μ = 1 imposed: Δχ² = +9.6·10³; data need μ ≳ 10⁶ | `15/` |
| Hubble tension | with SH0ES in the fit: H₀ = 69.2 (late, 4 nodes), ≤ 68.4 (early bump); negative well with CLASS ≤ 68.5 without SH0ES: not resolved | `10/`, `17/` |
| F(φ)R coupling | H₀ = 69.6 ± 0.8 without SH0ES (approximate CMB likelihood), 2.6σ from SH0ES | `18/` |
| Sorkin's Λ | right order of magnitude (Λ₀√V₀ = 0.74) but every variant tested is excluded or loses the prediction | `02/`–`06/` |
| Higgs portal | 10⁴⁴ vacuum-energy fine-tuning | `11/`, `derivations/d04` |

## Citation

```bibtex
@misc{Hertault2026darkclock,
  author = {Hertault, Hugo},
  title  = {The dark clock: the mimetic conformal mode as a unified dark sector},
  year   = {2026},
  doi    = {10.5281/zenodo.24877864},
  url    = {https://doi.org/10.5281/zenodo.24877864}
}
```

## Licence

MIT. Data: DESI DR2 (CobayaSampler/bao_data), Pantheon+ (PantheonPlusSH0ES/DataRelease), CMB priors of Chen, Huang & Wang
(2019).

## Acknowledgements

The codes and derivations of this repository were developed with the assistance of Claude (Anthropic). The author is responsible for the content.
