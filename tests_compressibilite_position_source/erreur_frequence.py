r"""Erreur de projection selon la frequence centrale f0 de l'ondelette, a taille de base N fixee.

Meme probleme, memes bases (propre, grassmann_k, voisin, paire, globale) et meme erreur que
grassmann_wave_equation.py :
    err_proj = sqrt( sum_k ||u(t_k) - P u(t_k)||_w^2 / sum_k ||u(t_k)||_w^2 ),   P = Phi Phi^T diag(w),
hors de la region SEM, sur la pire source de test (moyenne dans le CSV).

Seule f0 change. Les N_TRAIN sources d'entrainement, les sources de test, la region SEM et la duree sont les memes a
toutes les frequences. Au-dessus de --f0 (frequence de reference), le maillage et les snapshots sont raffines, pour
garder au moins autant de noeuds par longueur d'onde et de snapshots par periode.

    python erreur_frequence.py
    python erreur_frequence.py --N 45 --frequences 5 15 30

Les autres options sont celles de compressibilite_wave_equation.py ; --n-train est sans effet.
Resultats dans erreur_frequence_results/ : erreur_frequence_N<N>.png (une figure par N), resultats.csv, execution.log.
Tests : pytest test_grassmann.py
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compressibilite_wave_equation as cw
import grassmann_wave_equation as gw

TAILLES = (45, 60, 80)                                     # N fixes, une figure chacun
# Frequences centrales f0 (Hz). Pas en dessous de 3 Hz : le pic du Ricker est en 1.2 / f0, l'ondelette ne serait pas
# emise en entier pendant la duree simulee (1 s)
FREQUENCES = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0)
N_TRAIN = 20                                               # sources d'entrainement, communes a toutes les frequences
SORTIE = "erreur_frequence_results"


def at_frequency(a, f0, region):
    """Options du probleme a la frequence f0 : region SEM imposee, maillage et snapshots raffines si f0 > a.f0."""
    ratio = max(f0 / a.f0, 1.0)
    factor = int(np.ceil(ratio - 1e-9))                    # entier : la region reste calee sur les elements
    return argparse.Namespace(**{**vars(a), "f0": f0, "bloc": region, "y_separation": region[2],
                                 "elements": [factor * n for n in a.elements],
                                 "n_snapshots": int(np.ceil(ratio * a.n_snapshots - 1e-9))})


def study_frequency(a):
    """Erreurs pour chaque frequence, methode et N de a.N : lignes de resultats.csv."""
    print(f"Probleme de reference, f0 = {a.f0:g} Hz")
    region, rows = cw.build_problem(a).region, []
    for f0 in a.frequences:
        print(f"\n=== f0 = {f0:g} Hz ===")
        p = cw.build_problem(at_frequency(a, f0, region))
        for m, st in gw.summarize(gw.projection_data(p, a.taille_lot, a.N)[-1]).items():
            rows += [dict(f0=f0, methode=m, N=n, erreur_pire_cas=float(worst), erreur_moyenne=float(mean))
                     for n, (worst, mean) in zip(a.N, st)]
        cw.write_csv(a.output / "resultats.csv", rows)     # a chaque frequence : rien n'est perdu si on arrete
    return rows


def print_table(rows, n):
    """Affiche l'erreur de la pire source de test a la taille n : une ligne par frequence, une colonne par methode."""
    rows = [r for r in rows if r["N"] == n]
    print(f"\nErreur de projection, pire source de test, N = {n}")
    print(f"{'f0 (Hz)':>8s}" + "".join(f"{m:>13s}" for m in dict.fromkeys(r["methode"] for r in rows)))
    for f0 in dict.fromkeys(r["f0"] for r in rows):
        print(f"{f0:8g}" + "".join(f"{r['erreur_pire_cas']:13.2e}" for r in rows if r["f0"] == f0))


def plot_error_vs_frequency(path, rows, n):
    """erreur_frequence_N<n>.png : pire erreur selon f0, une courbe par methode."""
    rows = [r for r in rows if r["N"] == n]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in dict.fromkeys(r["methode"] for r in rows):
        mine = [r for r in rows if r["methode"] == m]
        ax.semilogy([r["f0"] for r in mine], [r["erreur_pire_cas"] for r in mine], "o-", color=gw.COULEURS.get(m),
                    label=m)
    ax.set_xlabel("frequence centrale f0 (Hz)")
    ax.set_ylabel(gw.ERREUR_PROJECTION)
    ax.set_title(f"Pire source de test, N = {n}, {N_TRAIN} sources d'entrainement")
    cw.save_figure(fig, [ax], path)


def run(a):
    """Etude complete : erreurs, puis un tableau et une figure par N."""
    rows = study_frequency(a)
    for n in a.N:
        print_table(rows, n)
        plot_error_vs_frequency(a.output / f"erreur_frequence_N{n}.png", rows, n)
    print(f"\nFigures et donnees : {a.output.resolve()}")


def parse_args(argv=None):
    """Options de compressibilite_wave_equation.py, plus --N et --frequences ; n_train vaut toujours N_TRAIN."""
    mine = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mine.add_argument("--N", type=int, nargs="+", default=TAILLES)
    mine.add_argument("--frequences", type=float, nargs="+", default=FREQUENCES)
    mine, others = mine.parse_known_args(argv)
    a = cw.parse_args(others, sortie=SORTIE)
    a.N, a.frequences, a.n_train = sorted(set(mine.N)), sorted(set(mine.frequences)), N_TRAIN
    return a


if __name__ == "__main__":
    cw.run_logged(run, parse_args())
