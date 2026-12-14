# Non-minimal coupling F(φ)R

Supplementary analysis, not part of `run_all.sh`. `fphi_r.py` fits plateau and bump profiles of F(t) = 1 − δ S(a) with an
approximate CMB likelihood (acoustic angle, damping-to-acoustic scale ratio, priors on ω_b and ω_c at recombination),
DESI DR2 BAO and Pantheon+; `fphi_r_profil.py` gives the likelihood profile in H₀. Set the data directory `D` at the top of
`fphi_r.py`. Outputs: `results/fphi_r.json`, `results/fphi_r_profil.json`.

Result: without SH0ES in the fit, H₀ = 69.6 ± 0.8 with G stronger by 1.8 % at recombination (2.6σ from SH0ES); with SH0ES included the best fit moves to 70.6.
