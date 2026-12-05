"""Tests de non-régression du projet The dark clock.  Lancer :  pytest -q tests/
Ils vérifient que le code redonne les nombres cités dans l'article."""
import os, subprocess, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from darkclock.constants import C, OMR, OB

HAVE_DATA = os.path.exists(os.path.join(ROOT, 'data', 'pp.cov'))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason='lancer data/fetch_data.py')

LNA = np.linspace(np.log(1e-8), 0, 6000)
LCDM = (0.6831124964438888, 0.11967861076811989)
W0WA = (0.6775968870631137, 0.12083180119903025, -0.8494187617018063, -0.5605768492264185)


def chi2(like, H, omc, ob=OB):
    o = like.observables(LNA if H.shape[0] == len(LNA) else np.linspace(np.log(1e-8), 0, H.shape[0]),
                         H[:, None], ob, omc + ob)
    return float(o['cmb'][0] + o['bao'][0] + o['sn'][0])


@needs_data
def test_reference_chi2():
    from darkclock import likelihood as like
    h, omc = LCDM
    assert abs(chi2(like, like.H_w0wa(LNA, h, omc, OB), omc) - 1422.03) < 0.02
    h, omc, w0, wa = W0WA
    assert abs(chi2(like, like.H_w0wa(LNA, h, omc, OB, w0, wa), omc) - 1413.50) < 0.02


@needs_data
def test_mimetic_constant_potential_is_lcdm():
    """V = const : le champ mimétique doit redonner ΛCDM (poussière + Λ)."""
    from darkclock import likelihood as like
    from darkclock.mimetic import H_mimetic
    h, omc = LCDM
    lna = np.linspace(np.log(1e-8), 0, 4000)
    V0 = (h**2 - omc - OB - OMR)/C**2
    H, E, V, T = H_mimetic(lna, omc, lambda t: (V0, 0.0), OB)
    o = like.observables(lna, H[:, None], OB, omc + OB)
    c = float(o['cmb'][0] + o['bao'][0] + o['sn'][0])
    assert abs(c - 1422.03) < 0.1
    assert abs(H[-1]*C - h) < 1e-3


def test_mimetic_exact_dust_integral():
    """ε a³ = C − ∫ a³ V̇ dt : contrôle de l'intégrateur pour un V(t) linéaire."""
    from darkclock.mimetic import H_mimetic
    lna = np.linspace(np.log(1e-8), 0, 4000)
    k = 1e-9
    H, E, V, T = H_mimetic(lna, 0.12, lambda t: (k*t, k), OB)
    a = np.exp(lna)
    integ = np.concatenate([[0], np.cumsum(0.5*((a[1:]**3 + a[:-1]**3)*k)*np.diff(T))])
    lhs = E*a**3
    rhs = 0.12/C**2 - integ
    assert np.max(np.abs(lhs - rhs))/(0.12/C**2) < 2e-3


def test_causal_volume_scaling():
    """En ère de matière (EdS) le 4-volume du passé causal croît comme t⁴."""
    from darkclock.sorkin import _vol_step
    n = 1
    st = tuple(np.zeros(n) for _ in range(5))
    ts = np.geomspace(1e-6, 1, 20001)
    Vs = []
    for i in range(1, len(ts)):
        tm = 0.5*(ts[i] + ts[i-1]); a = tm**(2/3)
        st, V = _vol_step(st, a, ts[i] - ts[i-1]); Vs.append(V[0])
    Vs = np.array(Vs); tt = ts[1:]
    m = (tt > 1e-2)
    slope = np.polyfit(np.log(tt[m]), np.log(Vs[m]), 1)[0]
    assert abs(slope - 4) < 0.02


def test_growth_lcdm_growth_index():
    """f = d ln D/d ln a ≈ Ω_m(a)^0.55 en ΛCDM (à 1 % près)."""
    from darkclock.growth import grow
    lna = np.linspace(np.log(1e-3), 0, 4000); a = np.exp(lna)
    h, omc = LCDM
    om = omc + OB; ode = h**2 - om - OMR
    H = np.sqrt(om*a**-3 + OMR*a**-4 + ode)/C
    g = grow(lna, H, omc/C**2*a**-3, OB/C**2*a**-3, np.zeros_like(a), ai=1e-2)
    f0 = -g['Theta'][-1]/g['dm'][-1]
    Om0 = om/h**2
    assert abs(f0/Om0**0.55 - 1) < 0.01


@pytest.mark.parametrize('script', sorted(f for f in os.listdir(os.path.join(ROOT, 'derivations'))
                                           if f.startswith('d') and f.endswith('.py')))
def test_symbolic_derivations(script):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'derivations', script)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr
    assert 'OK' in r.stdout.strip().splitlines()[-1]
