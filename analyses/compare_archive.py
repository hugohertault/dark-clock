"""Compare les balayages Monte-Carlo relancés (results/) aux résultats archivés du 4 décembre 2026
(results/archive_2026-12-04/) et écrit results/scans_summary.json.
Pour chaque configuration : meilleur χ² et Δχ² par rapport à ΛCDM, fraction d'univers valides.
Deux niveaux de comparaison : égalité numérique (meilleur χ² à 10^-6 près en relatif et même fraction valide)
et identité octet pour octet des fichiers (empreinte SHA-256)."""
import glob, hashlib, json, os
from darkclock.paths import RESULTS, res

A = os.path.join(RESULTS, 'archive_2026-12-04')
L0 = json.load(open(res('ref.json')))['lcdm']['chi2']


def best(d):
    b = d.get('best')
    return b[0] if isinstance(b, list) else b


sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
rows, n_same, n_diff, n_bytes, missing = [], 0, 0, 0, []
for f in sorted(glob.glob(os.path.join(A, '*.json'))):
    name = os.path.basename(f)
    new = os.path.join(RESULTS, name)
    if name.startswith('scan_') and name.count('_') == 1:
        new = new.replace('.json', '_None.json')
    if not os.path.exists(new):
        missing.append(name); continue
    o, n = json.load(open(f)), json.load(open(new))
    same = abs(best(o) - best(n)) <= 1e-6*max(1, abs(best(o))) and o.get('okfrac') == n.get('okfrac')
    n_same += same; n_diff += (not same)
    octets = sha(f) == sha(new); n_bytes += octets
    rows.append(dict(config=name[:-5], best_chi2=best(n), dchi2_vs_lcdm=best(n) - L0,
                     okfrac=n.get('okfrac'), identical_to_archive=bool(same), byte_identical=bool(octets)))
summary = dict(n_configs=len(rows), identical=n_same, byte_identical=n_bytes, different=n_diff, missing=missing, rows=rows)
json.dump(summary, open(res('scans_summary.json'), 'w'), indent=1)
print(f'{len(rows)} configurations relancées : {n_same} identiques à l\'archive ({n_bytes} octet pour octet), {n_diff} différentes, {len(missing)} manquantes')
for r in rows:
    if not r['identical_to_archive']:
        print('  différente :', r['config'], r['best_chi2'])
fam = {}
for r in rows:
    k = r['config'].split('_')[0]
    if r['best_chi2'] < 1e90:
        fam[k] = min(fam.get(k, 1e99), r['dchi2_vs_lcdm'])
print('meilleur Δχ² par famille :', {k: round(v, 1) for k, v in fam.items()})
