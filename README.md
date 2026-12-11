# The dark clock

**The mimetic conformal mode as a unified dark sector: construction, confrontation with DESI DR2, and limits**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://img.shields.io/badge/tests-11%20passing-brightgreen) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24877864.svg)](https://doi.org/10.5281/zenodo.24877864)
![data](https://img.shields.io/badge/data-DESI%20DR2%20%7C%20Pantheon%2B%20%7C%20Planck-orange)

Codes, symbolic derivations and simulations for the paper by H. Hertault (2026), archived on Zenodo:
[doi:10.5281/zenodo.24877864](https://doi.org/10.5281/zenodo.24877864).

📄 **Paper:** [`paper/dark_clock.pdf`](paper/dark_clock.pdf) (source [`paper/dark_clock.tex`](paper/dark_clock.tex)) ·
🔁 **Reproduce:** [below](#reproduce) · 📊 **Results:** [table](#main-results-reproduced)

<p align="center">
  <img src="figures/fig1_reconstruction_desi.png" width="90%" alt="Mimetic reconstruction of the DESI DR2 best fit">
  <br><em>The dark clock reproduces the DESI DR2 expansion exactly: the potential draws energy from the dust until
  z ≈ 0.79, then returns it, and the total dark fluid never crosses w = −1.</em>
</p>

## The result in one paragraph

The "dark clock" is the mimetic field φ: the conformal factor of the metric becomes a constrained field
(g^{μν}∂_μφ∂_νφ = −1) that serves as a cosmic clock (φ = t). Its Lagrange multiplier behaves exactly like cold dark matter,
its potential V(φ) like a dynamical dark energy, and the energy exchange between the two reproduces the DESI signal exactly
without a phantom instability. It passes every test performed (background, growth, lensing, clusters). Inside haloes the
clock becomes multivalued at the splashback radius, so the dark clock is an effective description of cold dark matter
outside haloes. It explains neither the **value** of Λ (the potential contains it) nor the Hubble tension.

## What is new

The mimetic framework, its "dust + potential" reading and the mimetic–unimodular link are known (Lim, Sawicki & Vikman 2010;
Chamseddine & Mukhanov 2013; Jiroušek, Shimada, Vikman & Yamaguchi 2022). The contributions of this repository are:

- the explicitly mimetic fit to DESI DR2 + Pantheon+ + Planck, with a comparison of potential families;
- the −3 % signature in massive-cluster counts at fixed H(z);
- where and when the clock becomes multivalued in haloes, a comparison of all known regularisations with core data, and
  the growing γ cutoff that gives the new bound γ ≲ 1–2·10⁻¹⁰ (c_s ≲ 3 km/s);
- a no-go for global conditions linking Λ to the mimetic dust, the curvature invariant μ = Ω_Λ Ω_m²/|Ω_k|³ and its
  exclusion, and the anthropic distribution of Λ counted in clock time;
- negative results: mimetic Higgs portal and screening of m_e by □φ, and a catalogue of Sorkin everpresent-Λ variants
  against DESI DR2 with a structural no-go.

<p align="center">
  <img src="figures/fig8_halos.png" width="85%" alt="Caustics and the growing gamma cutoff inside haloes">
  <br><em>Inside haloes the clock becomes multivalued (left), and a γ(□φ)² term gives a cutoff that grows with time
  (right), which yields the new bound γ ≲ 1–2·10⁻¹⁰.</em>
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
  00_reference                reference ΛCDM and w0wa fits
  01_conformal_chameleon      conformal chameleon scalar (first model, excluded)
  02_sorkin_everpresent       Sorkin's Λ against DESI DR2
  03_continuum_smoothing      Λ ∝ V^{-p}, smoothed Sorkin, unimodular diffusion
  04_anticorrelated_noise     fractional noise (Hurst exponent H)
  05_field_mass_relaxation    field mass / relaxation time
  06_quadratic_energy         |δ| and quadratic noise energies
  07_mimetic_background       mimetic potentials, reconstruction of DESI
  08_mimetic_growth_density   fσ₈, lensing, S₈, density, curvature
  09_mimetic_clusters         spherical collapse with injection, cluster counts
  10_hubble_tension           late H₀, early phase, γ(□φ)² term and S₈
  11_higgs_portal             Higgs portal, varying m_e, attractor, screening
  12_weyl_G                   Weyl rescaling, varying G
  13_lambda_global            global conditions between Λ and the mimetic dust
  14_lambda_quantum           quantum measures and observer selection in clock time
  15_lambda_curvature         curvature invariant μ
  16_mimetic_halos            caustics (spherical, Zel'dovich), regularisations, halo profiles, γ cutoff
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
python make_figures.py           # figures/
```

Likelihood reference (reproduced to 10⁻² by `tests/`):

| Model | χ² | parameters |
|---|---|---|
| ΛCDM | 1422.03 | h = 0.6831, ω_c = 0.1197 |
| w0wa | 1413.50 | w₀ = −0.849, w_a = −0.561 |

## Main results reproduced

| Question | Result | Code |
|---|---|---|
| Does constant V give ΛCDM? | yes, χ² = 1422.01 | `07/fit_mimetic.py` |
| Does it reproduce DESI? | exactly (χ² = 1413.50), no phantom (ε ≥ 0.956 ρ_c) | `07/recon_mimetic.py` |
| With a motivated potential? | cosine (axion) Δχ² = −6.7; the only scale-free potential (1/φ²) is excluded (+7215) | `07/` |
| Growth, lensing | identical to w0wa within 1–2 % (dark degeneracy) | `08/growth_test.py` |
| Clusters | ≈ −3 % counts relative to w0wa (Euclid/LSST) | `09/` |
| Haloes | outer caustic at 0.36 r_ta ≈ 1.5 R200m (splashback); half the DM multi-stream by z ≈ 15–25; no viable distinct core | `16/` |
| γ(□φ)² term | cutoff grows ×14 from z = 6 to 0; γ ≲ 1–2·10⁻¹⁰ | `16/caustique_zeldovich.py` |
| Global conditions on Λ | C unphysical in flat space; sequestering, null action (Δχ² = +267), closed mass excluded; 4-volumes tautological | `13/` |
| Quantum Λ / anthropic | Hartle–Hawking and Vilenkin excluded; flat prior gives ρ_Λ ≈ 10–30 × observed, coincidence at 2σ | `14/` |
| Curvature invariant μ | natural values excluded at 370–940σ; data need μ ~ 10⁶–10⁹ | `15/` |
| Hubble tension | H₀ ≤ 69.2 (late), ≤ 68.4 (early bump), ≤ 68.5 (negative well, CLASS): not resolved | `10/`, `17/` |
| F(φ)R coupling | H₀ = 69.6 ± 0.8, tension reduced to 2.6σ | `18/` |
| Sorkin's Λ | right order of magnitude (Λ₀√V₀ = 0.74) but excluded in every form | `02/`–`06/` |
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
