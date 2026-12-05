#!/usr/bin/env bash
# Rejoue les balayages Monte-Carlo (≈ 2,8 millions de cosmologies) listés dans scans.txt.
# Usage : ./run_scans.sh [nb_processus]   (défaut 3). Environ 15–30 min sur 4 cœurs.
cd "$(dirname "$0")"; mkdir -p logs
NP=${1:-3}
grep -v '^#' scans.txt | xargs -P "$NP" -L 1 bash -c 'd=$0; f=$1; shift 1; (cd analyses/$d && python3 $f "$@") > logs/scan_${f%.py}_$(echo "$@" | tr " " "_").log 2>&1 || echo "ÉCHEC $d $f $@"'
echo "TERMINÉ"
