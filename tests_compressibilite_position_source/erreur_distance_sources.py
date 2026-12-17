r"""Erreur de projection selon la distance h entre les sources d'entrainement, a taille de base N fixee.

Meme probleme, memes bases (propre, grassmann_k, voisin, paire, globale) et meme erreur que
grassmann_wave_equation.py :
    err_proj = sqrt( sum_k ||u(t_k) - P u(t_k)||_w^2 / sum_k ||u(t_k)||_w^2 ),   P = Phi Phi^T diag(w),
hors de la region SEM, sur la pire source de test (moyenne dans le CSV).

Seul h change. Les sources d'entrainement sont equireparties sur l'intervalle des sources, extremites comprises : un
petit h donne donc plus de sources. Les N_TEST sources de test sont les memes pour tous les h.

    python erreur_distance_sources.py
    python erreur_distance_sources.py --N 45 --distances 28 14 7

--distances : en metres, ajustees pour diviser l'intervalle des sources (il faut au moins max(NOEUDS) sources). Les
autres options sont celles de compressibilite_wave_equation.py ; --n-train et --n-sources sont sans effet.
Resultats dans erreur_distance_sources_results/ : erreur_distance_N<N>.png (une figure par N), resultats.csv,
execution.log. Tests : pytest test_grassmann.py
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

import compressibilite_wave_equation as cw
import grassmann_wave_equation as gw
from sem2d_depot import simulate_snapshots, source_matrix

TAILLES = (45, 60, 80)                                     # N fixes, une figure chacun
DISTANCES = (28.0, 20.0, 14.0, 10.0, 7.0, 5.0, 3.5, 2.5)   # distances h entre sources d'entrainement (m)
N_TEST = 100                                               # sources de test, communes a toutes les distances
SORTIE = "erreur_distance_sources_results"


def training_positions(x_lo, x_hi, distances):
    """Positions d'entrainement pour chaque distance, de la plus grande a la plus petite : un tableau par nombre
    d'intervalles, arrondi a l'entier le plus proche."""
    intervals = sorted({int(round((x_hi - x_lo) / h)) for h in distances})
    if intervals[0] + 1 < max(gw.NOEUDS):
        raise ValueError(f"distance trop grande : il faut au moins {max(gw.NOEUDS)} sources d'entrainement, "
                         f"donc h <= {(x_hi - x_lo) / (max(gw.NOEUDS) - 1):g} m")
    return [np.linspace(x_lo, x_hi, m + 1) for m in intervals]


def test_positions(x_lo, x_hi):
    """Milieux de N_TEST intervalles egaux."""
    return x_lo + (np.arange(N_TEST) + 0.5) * (x_hi - x_lo) / N_TEST


test_positions.__test__ = False                            # pas un test pytest


def study_distance(p, a):
    """Erreurs pour chaque distance, methode et N de a.N : lignes de resultats.csv."""
    w, (x_lo, x_hi) = p.w[p.idx_R], p.x_sources[[0, -1]]       # ddl hors de la region SEM

    def simulate(x):
        """Champs (ddl hors region SEM, source, instant) des sources placees en x."""
        return np.concatenate([simulate_snapshots(p, source_matrix(p, x[i:i + a.taille_lot]))[p.idx_R]
                               for i in range(0, x.size, a.taille_lot)], axis=1)

    x_test = test_positions(x_lo, x_hi)
    U, rows = simulate(x_test), []                         # simulees une seule fois
    for x_train in training_positions(x_lo, x_hi, a.distances):
        h, n_train = float(x_train[1] - x_train[0]), x_train.size
        print(f"\nh = {h:g} m ({h / p.lam:.3f} lambda_0), {n_train} sources d'entrainement")
        err = gw.compute_errors(lambda sources: U[:, sources - n_train], w, np.concatenate([x_train, x_test]),
                                np.arange(n_train), n_train + np.arange(N_TEST),
                                gw.build_bases(simulate(x_train), w)[0], N_TEST, a.N)
        for m, st in gw.summarize(err).items():
            rows += [dict(distance_m=h, distance_lambda0=float(h / p.lam), n_train=n_train, methode=m, N=n,
                          erreur_pire_cas=float(worst), erreur_moyenne=float(mean))
                     for n, (worst, mean) in zip(a.N, st)]
        cw.write_csv(a.output / "resultats.csv", rows)     # a chaque distance : rien n'est perdu si on arrete
    return rows


def print_table(rows, n):
    """Affiche l'erreur de la pire source de test a la taille n : une ligne par distance, une colonne par methode."""
    rows = [r for r in rows if r["N"] == n]
    methods = list(dict.fromkeys(r["methode"] for r in rows))
    print(f"\nErreur de projection, pire source de test, N = {n}")
    print(f"{'h (m)':>8s} {'sources':>8s}" + "".join(f"{m:>13s}" for m in methods))
    for h in dict.fromkeys(r["distance_m"] for r in rows):
        mine = [r for r in rows if r["distance_m"] == h]
        print(f"{h:8.3g} {mine[0]['n_train']:8d}" + "".join(f"{r['erreur_pire_cas']:13.2e}" for r in mine))


def plot_error_vs_distance(path, rows, n, lam):
    """erreur_distance_N<n>.png : pire erreur selon h, une courbe par methode ; en haut, h en longueurs d'onde."""
    rows = [r for r in rows if r["N"] == n]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in dict.fromkeys(r["methode"] for r in rows):
        mine = [r for r in rows if r["methode"] == m]
        ax.loglog([r["distance_m"] for r in mine], [r["erreur_pire_cas"] for r in mine], "o-",
                  color=gw.COULEURS.get(m), label=m)
    distances = sorted({r["distance_m"] for r in rows})
    ax.set_xticks(distances, [f"{h:.3g}" for h in distances])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("distance h entre les sources d'entrainement (m)")
    ax.set_ylabel(gw.ERREUR_PROJECTION)
    top = ax.secondary_xaxis("top", functions=(lambda h: h / lam, lambda r: r * lam))
    top.set_xticks([h / lam for h in distances], [f"{h / lam:.2g}" for h in distances])
    top.xaxis.set_minor_formatter(NullFormatter())
    top.set_xlabel(r"h / $\lambda_0$")
    ax.set_title(f"Pire source de test, N = {n}")
    cw.save_figure(fig, [ax], path)


def run(a):
    """Etude complete : erreurs, puis un tableau et une figure par N."""
    p = cw.build_problem(a)
    print(f"(remplacees ici par {N_TEST} sources de test fixes et des sources d'entrainement de distance variable)")
    rows = study_distance(p, a)
    for n in a.N:
        print_table(rows, n)
        plot_error_vs_distance(a.output / f"erreur_distance_N{n}.png", rows, n, p.lam)
    print(f"\nFigures et donnees : {a.output.resolve()}")


def parse_args(argv=None):
    """Options de compressibilite_wave_equation.py, plus --N et --distances."""
    mine = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mine.add_argument("--N", type=int, nargs="+", default=TAILLES)
    mine.add_argument("--distances", type=float, nargs="+", default=DISTANCES)
    mine, others = mine.parse_known_args(argv)
    a = cw.parse_args(others, sortie=SORTIE)
    a.N, a.distances = sorted(set(mine.N)), mine.distances
    return a


if __name__ == "__main__":
    cw.run_logged(run, parse_args())
