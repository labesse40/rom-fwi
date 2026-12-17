r"""Erreur de MOR-TL avec une seule source d'entrainement, selon la distance d entre cette source et la source de test.

Meme probleme, memes modeles reduits et meme erreur (err_reduit, domaine entier) que compressibilite_wave_equation.py.
La base est construite avec une seule position de source, x_0 :
    MOR-TL d'ordre L    Gram-Schmidt du depot (seuil eps) sur u(x_0) et ses derivees d^k u / dx_s^k (x_0), k = 1..L ;
    QR-MOR              la meme chose sans les derivees (L = 0), pour comparer.
Le modele reduit est ensuite resolu pour des sources placees en x_0 + d, et compare au SEM complet de chacune.

Attendu : la base d'ordre L contient le developpement de Taylor de u en x_0 a l'ordre L, donc une erreur en O(d^(L+1))
pour d petit, jusqu'a un plancher, l'erreur en d = 0, fixe par le seuil eps et le nombre de snapshots.

    python erreur_mortl_distance.py
    python erreur_mortl_distance.py --x0 250 --eps 1e-6 --ordres 1 2 3 --distance-max 50

Les sources de test vont de x_0 vers le bord le plus eloigne de l'intervalle des sources, sans en sortir. Les autres
options sont celles de compressibilite_wave_equation.py ; celles qui concernent les bases, --n-train et --n-sources sont
sans effet.
Resultats dans erreur_mortl_distance_results/ : erreur_mortl_distance.png, resultats.csv, execution.log.
Tests : pytest test_compressibilite_wave_equation.py
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compressibilite_wave_equation as cw

EPS = 1e-2                                                 # seuil du Gram-Schmidt
ORDRES = (0, 1, 2)                                         # ordres L, une base chacun (0 : QR-MOR)
DISTANCE_MIN, DISTANCE_MAX = 0.5, 30.0                     # distances d > 0 extremes (m)
N_TEST = 40                                                # distances, en progression geometrique, en plus de d = 0
SORTIE = "erreur_mortl_distance_results"
COULEURS = ("tab:red", "tab:purple", "tab:orange", "tab:green", "tab:blue")        # selon L


def single_source_problem(a):
    """Probleme de compressibilite_wave_equation.py avec x_0 pour seule source d'entrainement. Retourne (p, distances) :
    p.test[i] est la source a la distance distances[i] de x_0."""
    p = cw.build_problem(a)
    x_lo, x_hi = p.x_sources[[0, -1]]
    x0 = (x_lo + x_hi) / 2 if a.x0 is None else a.x0
    if not x_lo <= x0 <= x_hi:
        raise SystemExit(f"--x0 : entre {x_lo:g} et {x_hi:g} m")
    side = 1 if x_hi - x0 >= x0 - x_lo else -1             # vers le bord le plus eloigne
    farthest = min(a.distance_max, max(x_hi - x0, x0 - x_lo))
    distances = np.append(0.0, np.geomspace(DISTANCE_MIN, farthest, N_TEST))
    p.x_sources = np.append(x0, x0 + side * distances)
    p.train, p.test = np.array([0]), np.arange(1, p.x_sources.size)
    p.g = cw.source_matrix(p, p.x_sources)
    print(f"(remplacees ici par une source d'entrainement en x_0 = {x0:g} m et {p.test.size} sources de test, de x_0 a "
          f"{p.x_sources[-1]:g} m)")
    return p, distances


def build_bases(p, a):
    """Une base par configuration et par ordre L : liste de dict(config, ordre, eps, N, Phi)."""
    candidates = [cw.simulate_snapshots(p, cw.source_matrix(p, p.x_sources[p.train], k))[:, 0]
                  for k in range(max(a.ordres) + 1)]
    bases = []
    for config, (_, iR) in p.configs.items():
        for order in a.ordres:
            Phi = cw.depot_basis(p, candidates[:order + 1], iR, a.eps)
            bases.append(dict(config=config, ordre=order, eps=a.eps, N=Phi.shape[1], Phi=Phi))
    return bases


def name(basis):
    """Nom de la methode selon l'ordre."""
    return f"MOR-TL ordre {basis['ordre']}" if basis["ordre"] else "QR-MOR"


def results_rows(bases, distances, lam):
    """Lignes de resultats.csv : une par base et par distance."""
    return [dict(configuration=b["config"], methode=name(b), eps=b["eps"], N=b["N"], distance_m=float(d),
                 distance_lambda0=float(d / lam), erreur=float(e), projection=float(q))
            for b in bases for d, e, q in zip(distances, b["erreur"], b["projection"])]


def print_table(bases, distances, config):
    """Affiche l'erreur du modele reduit : une ligne par distance, une colonne par base."""
    mine = [b for b in bases if b["config"] == config]
    print(f"\n=== {config} : erreur relative du modele reduit selon la distance d, eps = {mine[0]['eps']:g} ===")
    print(f"{'d (m)':>8s}" + "".join(f"{name(b):>16s}" for b in mine))
    print(f"{'N':>8s}" + "".join(f"{b['N']:16d}" for b in mine))
    for i, d in enumerate(distances):
        print(f"{d:8.2f}" + "".join(f"{b['erreur'][i]:16.2e}" for b in mine))


def plot_error_vs_distance(path, p, bases, distances):
    """erreur_mortl_distance.png : erreur selon d, une courbe par ordre, un panneau par configuration ; en haut, d en
    longueurs d'onde. Pointilles : loi attendue en d^(L + 1), ancree au premier point nettement au-dessus du plancher
    (10 fois l'erreur en d = 0)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    d = distances[1:]                                      # d = 0 n'a pas de place sur un axe log
    for ax, config in zip(axes, p.configs):
        for b in bases:
            if b["config"] != config:
                continue
            e, power = b["erreur"], b["ordre"] + 1
            color = COULEURS[b["ordre"] % len(COULEURS)]
            ax.loglog(d, e[1:], color=color, label=f"{name(b)}, N = {b['N']}")
            i = np.argmax(e > 10 * e[0])
            if i:
                ax.loglog(d, e[i] * (d / distances[i]) ** power, ":", color=color, lw=1,
                          label="loi en d" + f"^{power}" * (power > 1))
        ax.set(xlabel="distance d entre la source de test et la source d'entrainement (m)",
               title=f"{config}, eps = {bases[0]['eps']:g}", ylim=(min(b["erreur"][1:].min() for b in bases) / 2, 3))
        top = ax.secondary_xaxis("top", functions=(lambda x: x / p.lam, lambda r: r * p.lam))
        top.set_xlabel(r"d / $\lambda_0$")
    axes[0].set_ylabel(cw.ERREUR_REDUIT)
    cw.save_figure(fig, axes, path)


def run(a):
    """Etude complete : bases, erreurs, tableaux et figure."""
    p, distances = single_source_problem(a)
    bases = build_bases(p, a)
    cw.evaluate(p, bases, a.taille_lot)
    cw.write_csv(a.output / "resultats.csv", results_rows(bases, distances, p.lam))
    for config in p.configs:
        print_table(bases, distances, config)
    plot_error_vs_distance(a.output / "erreur_mortl_distance.png", p, bases, distances)
    print(f"\nFigures et donnees : {a.output.resolve()}")


def parse_args(argv=None):
    """Options de compressibilite_wave_equation.py, plus --x0, --eps, --ordres et --distance-max."""
    mine = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mine.add_argument("--x0", type=float)
    mine.add_argument("--eps", type=float, default=EPS)
    mine.add_argument("--ordres", type=int, nargs="+", default=ORDRES)
    mine.add_argument("--distance-max", type=float, default=DISTANCE_MAX)
    options, others = mine.parse_known_args(argv)
    if options.eps < cw.EPS_MIN_DEPOT or min(options.ordres) < 0 or options.distance_max <= DISTANCE_MIN:
        raise SystemExit(f"il faut --eps >= {cw.EPS_MIN_DEPOT:g}, --ordres >= 0 et --distance-max > {DISTANCE_MIN:g}")
    a = cw.parse_args(others, sortie=SORTIE)
    a.x0, a.eps, a.ordres, a.distance_max = options.x0, options.eps, sorted(set(options.ordres)), options.distance_max
    return a


if __name__ == "__main__":
    cw.run_logged(run, parse_args())
