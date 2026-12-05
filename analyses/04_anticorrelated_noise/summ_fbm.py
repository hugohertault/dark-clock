from darkboson.paths import res as rpath
import json, glob, numpy as np
ref=json.load(open(rpath('ref.json'))); L0=ref['lcdm']['chi2']; N0=10**242.8
rows=[]
for f in sorted(glob.glob(rpath('fbm_*.json'))):
    d=json.load(open(f)); b=d['best'][0]
    rows.append((d['H'],d['A'],d['okfrac'],b-L0,d['n_within4'],d['n_within10'],d['n_within100'],d['ntot']))
for r in sorted(rows): print('H=%.2f A=%.2f ok=%.3f dchi2min=%.1f n4=%d n10=%d n100=%d / %d'%r)
for H in [0.375,0.5,0.6,0.7,0.8,0.9,0.95]: print('H',H,'log10 alpha requis',round(np.log10(0.74)+(0.5-H)*242.8,1))
