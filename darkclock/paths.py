"""Chemins du dépôt : données (DARKCLOCK_DATA, défaut <repo>/data) et résultats (<repo>/results)."""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DARKCLOCK_DATA', os.path.join(ROOT, 'data'))
RESULTS = os.environ.get('DARKCLOCK_RESULTS', os.path.join(ROOT, 'results'))
FIGURES = os.path.join(ROOT, 'figures')
os.makedirs(RESULTS, exist_ok=True)

def res(name):
    """Chemin d'un fichier de résultats."""
    return os.path.join(RESULTS, name)

def load(name):
    with open(res(name)) as f:
        return json.load(f)

def save(obj, name, **kw):
    kw.setdefault('indent', 1)
    with open(res(name), 'w') as f:
        json.dump(obj, f, ensure_ascii=False, **kw)
