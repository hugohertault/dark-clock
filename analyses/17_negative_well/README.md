# Negative potential well and the full CMB (CLASS)

Supplementary analysis, not part of `run_all.sh`: it needs external codes.

- `class_mim.patch`: patch for CLASS v3 adding `fluid_equation_of_state = MIM` (parameters `omega_mim`, `zc_mim`, `s_mim`;
  use with `cs2_fld = 0`, `use_ppf = no`). The fluid carries the excess mimetic dust and the pressure −V.
- `classlike.py`: Planck 2018 plik-lite TTTEEE + low-ℓ TT bins + τ prior (via `planck-lite-py`), DESI DR2 BAO, Pantheon+,
  optional SH0ES. Edit the paths at the top (CLASS executable, planck-lite-py data, DESI/Pantheon+ files).
- `fits.py`: profiles in the removed density Δω, refitting the six ΛCDM parameters. Output: `results/negative_well_class_fits.json`.
- `mimwell.py`, `growth_well.py`, `s8_bump.py`: the earlier distance-prior and linear-growth estimates (superseded by CLASS).

Result: without SH0ES the well gives at most H₀ = 68.5 (ΛCDM 68.3) and raises S₈; see the paper, section "Results V".
