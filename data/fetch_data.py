"""Télécharge les données publiques utilisées par la vraisemblance dans ce dossier.
  DESI DR2 BAO : https://github.com/CobayaSampler/bao_data (desi_bao_dr2)
  Pantheon+    : https://github.com/PantheonPlusSH0ES/DataRelease
Les priors CMB (Chen, Huang & Wang 2019) sont inscrits dans darkclock/likelihood.py."""
import os, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
B = 'https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/'
P = 'https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/'
FILES = {
    'desi_gaussian_bao_ALL_GCcomb_mean.txt': B + 'desi_gaussian_bao_ALL_GCcomb_mean.txt',
    'desi_gaussian_bao_ALL_GCcomb_cov.txt': B + 'desi_gaussian_bao_ALL_GCcomb_cov.txt',
    'pp.dat': P + 'Pantheon%2BSH0ES.dat',
    'pp.cov': P + 'Pantheon%2BSH0ES_STAT%2BSYS.cov',
}
for name, url in FILES.items():
    dst = os.path.join(HERE, name)
    if os.path.exists(dst):
        print('déjà présent :', name); continue
    print('téléchargement :', url)
    urllib.request.urlretrieve(url, dst)
print('ok')
