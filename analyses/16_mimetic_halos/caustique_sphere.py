"""Effondrement sphérique sans collisions (orbites radiales) dans un univers Einstein-de Sitter.

But : dire OÙ et QUAND l'écoulement à un seul flux (celui de la poussière mimétique, u = ∂φ)
cesse d'exister. Tant qu'aucune coquille n'a croisé une autre, l'écoulement est à un flux et le
champ mimétique φ (temps propre le long des géodésiques) est univalué : poussière mimétique et
matière noire froide ont exactement la même dynamique. Au premier croisement, φ devient multivalué.

Modèle : accrétion secondaire auto-similaire sur une perturbation ponctuelle (Fillmore & Goldreich
1984 ; Bertschinger 1985), δM/M ∝ M^-1. Unités G = 1, ρ_fond = 1/(6π t²), t_i = 1.
Sorties : instant du premier croisement (comparé à δ_lin = 1,686), position des caustiques
rapportée au rayon de retournement r_ta, nombre de flux en fonction du rayon, pente de densité,
masse contenue dans la région multi-flux, densité moyenne à l'intérieur de la caustique externe.
Usage : python caustique_sphere.py [N] [t_fin]
"""
from darkboson.paths import res as rpath
import numpy as np, json, sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
TF = float(sys.argv[2]) if len(sys.argv) > 2 else 3000.0
ti = 1.0
rho_b = lambda t: 1.0 / (6 * np.pi * t**2)
# coquilles équiréparties en masse, flot de Hubble initial
Mmax = 1.0
m0 = 0.009 * Mmax                                 # graine ponctuelle : δ_i(M) = m0/M ; la coquille M = Mmax/2 se retourne vers t ≈ 1000
M_start = 3 * m0                                  # pas de coquilles initialement non linéaires (Δ_i ≤ 1/3)
m = np.full(N, (Mmax - M_start) / N)
Mlag = M_start + np.cumsum(m) - 0.5 * m           # masse lagrangienne (fond) au centre de la coquille
mc = m0 + M_start                                 # masse centrale : graine + fond intérieur à la première coquille
r = (3 * Mlag / (4 * np.pi * rho_b(ti)))**(1 / 3)
v = 2 / (3 * ti) * r
Delta_i = m0 / Mlag                                # surdensité moyenne initiale (vitesse non perturbée)
# collapse prédit (théorie linéaire, mode croissant = 3/5 de Δ_i) : (3/5)Δ_i (t/ti)^(2/3) = 1,686
t_coll_pred = ti * (1.686 / (0.6 * Delta_i))**1.5
t_ta_pred = ti * (1.062 / (0.6 * Delta_i))**1.5

def accel(r, eps):
    order = np.argsort(np.abs(r))
    Menc = np.empty(N)
    Menc[order] = mc + np.cumsum(m[order]) - 0.5 * m[order]
    return -Menc * r / (r * r + eps * eps)**1.5, Menc

crossed = np.zeros(N, bool)                        # coquilles déjà passées par le centre
rmax_avant = np.zeros(N); t_ta_own = np.zeros(N)   # rayon et instant de retournement propres
apo1 = np.zeros(N); t_apo1 = np.zeros(N); fini1 = np.zeros(N, bool)   # premier apocentre après traversée
def r_turn(r, v):
    # rayon de retournement courant : frontière, parmi les coquilles jamais passées par le centre,
    # entre celles qui tombent (v < 0) et celles qui s'éloignent encore (v > 0)
    fresh = np.where(~crossed)[0]
    outgoing = fresh[v[fresh] > 0]
    if len(outgoing) == 0: return np.abs(r).max()
    return r[outgoing[0]]

t = ti; eps = 1e-3 * r[0]; first_cross = None
a, Menc = accel(r, eps)
snap_times = [TF / 8, TF / 4, TF / 2, TF]; snaps = {}
while t < TF:
    rta = r_turn(r, v)
    eps = 0.003 * rta
    tdyn = np.sqrt((r * r + eps * eps)**1.5 / Menc)
    dt = min(0.03 * tdyn.min(), 0.002 * t, TF - t + 1e-12)
    v += 0.5 * dt * a; r += dt * v
    neg = r < 0; r[neg] = -r[neg]; v[neg] = -v[neg]; crossed |= neg   # orbite radiale : traversée du centre = réflexion
    a, Menc = accel(r, eps); v += 0.5 * dt * a; t += dt
    up = (~crossed) & (r > rmax_avant); rmax_avant[up] = r[up]; t_ta_own[up] = t
    track = crossed & ~fini1
    up = track & (r > apo1); apo1[up] = r[up]; t_apo1[up] = t
    fini1 |= track & (v < 0) & (apo1 > 0) & (r < apo1 * 0.999)
    if first_cross is None:
        # premier croisement de coquilles : l'ordre radial n'est plus l'ordre lagrangien
        if np.any(np.diff(r) < 0):
            i = int(np.argmax(np.diff(r) < 0))
            first_cross = dict(t=t, shell=i, t_coll_pred=float(t_coll_pred[i]), r_ta_shell=None)
    for ts in snap_times:
        pass
    for ts in snap_times:
        if ts not in snaps and t >= ts:
            snaps[ts] = (r.copy(), v.copy(), t)

def analyse(r, v, t):
    rta = r_turn(r, v)
    # nombre de flux : r est une fonction de l'indice lagrangien ; un rayon R est traversé autant
    # de fois que r_i - R change de signe le long de i
    R = np.geomspace(1e-3 * rta, 3 * rta, 400)
    s = np.sign(r[None, :] - R[:, None])
    nstreams = (np.abs(np.diff(s, axis=1)) > 0).sum(1)
    multi = nstreams > 1
    r_c1 = R[multi].max() if multi.any() else 0.0        # caustique la plus externe
    # densité : histogramme radial
    edges = np.geomspace(1e-2 * rta, 2 * rta, 40)
    Mh, _ = np.histogram(r, bins=edges, weights=m)
    rc = np.sqrt(edges[1:] * edges[:-1]); rho = Mh / (4 * np.pi / 3 * np.diff(edges**3))
    sel = (rc > 0.03 * rta) & (rc < 0.2 * rta) & (rho > 0)
    slope = np.polyfit(np.log(rc[sel]), np.log(rho[sel]), 1)[0]
    M_in = m[np.abs(r) < r_c1].sum() + mc
    mean_rho_in = M_in / (4 * np.pi / 3 * r_c1**3) / rho_b(t)
    # rayon R200m : densité moyenne = 200 ρ_fond
    rs = np.sort(np.abs(r)); Mc = mc + np.cumsum(m[np.argsort(np.abs(r))])
    dens = Mc / (4 * np.pi / 3 * rs**3) / rho_b(t)
    i200 = np.where(dens >= 200)[0]
    R200 = rs[i200.max()] if len(i200) else np.nan
    # caustiques internes successives : rayons où le nombre de flux change
    jumps = R[1:][np.diff(nstreams) != 0]
    rc36 = 0.36 * rta
    rho36 = (m[np.abs(r) < rc36].sum() + mc) / (4 * np.pi / 3 * rc36**3) / rho_b(t)
    return dict(t=t, r_ta=rta, densite_moyenne_dans_0p36_rta_sur_fond=float(rho36),
                R200m_sur_0p36_rta=float(R200 / rc36), r_caustique_ext=r_c1, r_c1_sur_r_ta=r_c1 / rta,
                pente_densite_0p03_0p2_rta=float(slope), flux_max=int(nstreams.max()),
                M_multiflux_sur_M_ta=float(M_in / (m[np.abs(r) < rta].sum() + mc)),
                densite_moyenne_dans_caustique_sur_fond=float(mean_rho_in),
                R200m_sur_r_c1=float(R200 / r_c1) if r_c1 > 0 else None,
                caustiques_sur_r_ta=[float(x / rta) for x in jumps[::-1][:8]])

ok = fini1 & (t_apo1 > 0)
# rayon de retournement du flux au moment du premier apocentre : r_ta(t) ∝ t^(8/9) (auto-similaire),
# normalisé par le propre r_ta de la coquille à son propre t_ta
rapport_apo = apo1[ok] / rmax_avant[ok]
rta_then = rmax_avant[ok] * (t_apo1[ok] / t_ta_own[ok])**(8 / 9)
apocentre = dict(n=int(ok.sum()), apo1_sur_rta_propre_mediane=float(np.median(rapport_apo)),
                 t_apo1_sur_t_ta_mediane=float(np.median(t_apo1[ok] / t_ta_own[ok])),
                 apo1_sur_rta_courant_mediane=float(np.median(apo1[ok] / rta_then)))
res = dict(N=N, t_fin=TF, premier_croisement=first_cross, premier_apocentre=apocentre,
           instantanes=[analyse(*snaps[ts]) for ts in sorted(snaps)])
print(json.dumps(res, indent=1, ensure_ascii=False))
r_, v_, t_ = snaps[TF] if TF in snaps else snaps[sorted(snaps)[-1]]
bad = np.where(np.diff(r_) < 0)[0]
print('croisements (indices lagrangiens) :', bad[:5], bad[-5:], 'r/r_ta =', r_[bad[-3:]] / r_turn(r_, v_))
json.dump(res, open(rpath('caustique_sphere.json'), 'w'), indent=1, ensure_ascii=False)
