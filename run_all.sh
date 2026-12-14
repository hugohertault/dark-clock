#!/usr/bin/env bash
# Rejoue toutes les analyses légères dans l'ordre des dépendances. Sorties : results/*.json, logs/*.log
# Les grands balayages Monte-Carlo (Sorkin, lissage, fBm, masse, |δ|) sont dans run_scans.sh.
set -e
cd "$(dirname "$0")"
run() { d=$1; f=$2; shift 2; echo ">>> $d/$f $*"; (cd analyses/$d && python3 $f "$@") > logs/${f%.py}${*:+_$(echo $* | tr ' ' '_')}.log 2>&1 && tail -3 logs/${f%.py}${*:+_$(echo $* | tr ' ' '_')}.log; }
run 00_reference fitref.py
run 00_reference robustesse.py
run 01_conformal_chameleon sym.py
run 01_conformal_chameleon num.py
run 01_conformal_chameleon higgs.py
run 01_conformal_chameleon verifs_omega.py
run 03_continuum_smoothing fit_p.py
run 03_continuum_smoothing fit_p2.py
run 03_continuum_smoothing fit_diff.py
run 03_continuum_smoothing fit_diff2.py
run 05_field_mass_relaxation controles_mn.py
run 07_mimetic_background fit_mimetic.py
run 07_mimetic_background recon_mimetic.py
run 07_mimetic_background bump_check.py
run 08_mimetic_growth_density growth_test.py
run 08_mimetic_growth_density curv.py
run 09_mimetic_clusters collapse.py
run 09_mimetic_clusters massfunc.py
run 10_hubble_tension h0_late.py
run 10_hubble_tension h0_early.py
run 10_hubble_tension cs_s8.py
run 11_higgs_portal h0_me.py
run 11_higgs_portal dp_attractor.py
run 11_higgs_portal ecrantage_courbure.py
run 12_weyl_G weyl_g.py
run 13_lambda_global lambda_globale.py
run 14_lambda_quantum observateurs.py
run 15_lambda_curvature courbure.py
run 16_mimetic_halos caustique_sphere.py 3000 1000
run 16_mimetic_halos caustique_autosimilaire.py
run 16_mimetic_halos caustique_zeldovich.py
run 16_mimetic_halos halos_profils.py
echo "TERMINÉ"
