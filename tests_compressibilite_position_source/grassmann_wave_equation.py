r"""Bases locales interpolees sur la variete de Grassmann pour l'equation des ondes, parametre = position x_s de la
source. Le probleme est celui de compressibilite_wave_equation.py.

Bases comparees, a taille N egale :
    propre        POD de la source de test elle-meme : la meilleure erreur possible, mais il faut l'avoir simulee ;
    grassmann_k   bases locales des k sources d'entrainement les plus proches, interpolees (grassmann.py) ;
    voisin        base locale de la source d'entrainement la plus proche ;
    paire         POD des snapshots des deux sources voisines reunis ;
    globale       POD des snapshots de toutes les sources d'entrainement.

1. Projection : les bases representent-elles bien les champs des sources de test ? Sur tous les snapshots d'une source,
       err = sqrt( sum_k ||u(t_k) - P u(t_k)||_w^2 / sum_k ||u(t_k)||_w^2 ),   P projecteur w-orthogonal sur la base.
2. Modele reduit complet, avec grassmann_k, paire et globale, dans les deux configurations de
   compressibilite_wave_equation.py ("region_SEM+reduit" et "POD_seul") : erreur sur le domaine entier (meme formule, le
   champ reduit a la place de P u) et temps de calcul pour une nouvelle source. Ce temps en ligne comprend :
       grassmann_k       interpolation, operateurs reduits, projection de la source, pas de temps ;
       paire, globale    projection de la source, pas de temps (les operateurs reduits sont calcules a l'avance).
   Il ne comprend pas la reconstruction du champ sur tous les ddl. Hors ligne : simulations d'entrainement, POD et tous
   les precalculs ; rentable quand le gain par source les a rembourses.

    python grassmann_wave_equation.py
    python grassmann_wave_equation.py --n-train 40

Les options du probleme sont celles de compressibilite_wave_equation.py (celles qui ne concernent que ses methodes, ses
temps ou ses GIF sont sans effet ici). Resultats dans grassmann_wave_equation_results/n_train_<--n-train>/ (--output
remplace grassmann_wave_equation_results, le sous-dossier reste) :
    projection       erreur_N.png, erreur_position.png, angles.png, resultats.csv ;
    modele reduit    erreur_cout.png, modele_reduit.csv ;
    execution.log    tout ce qui s'affiche.
Tests : pytest tests_grassmann.py
"""
import csv
import time
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla
from matplotlib.ticker import LogLocator, NullFormatter
from threadpoolctl import threadpool_limits

import compressibilite_wave_equation as cw
from grassmann import CompactGrassmannInterpolator, GrassmannDomainError, GrassmannInterpolator, principal_angles
from utilities2D.solvers.rom import reduced_row_operators

PARTIE = "reste"           # projection ; "reste" : bases et erreurs hors de la region SEM ; "tout" : domaine entier
N_BASES = (5, 10, 20, 30, 40, 45, 60, 80, 150, 300, 500, 800, 1000)   # une base locale a au plus N_SNAPSHOTS modes
N_FIGURE = 45              # taille N (prise dans N_BASES) de erreur_position.png et des angles selon l'ecart
NOEUDS = (2, 3)            # nombres k de sources voisines interpolees
MARGE = 0.1                # interpolation refusee si un angle principal depasse pi/2 - MARGE (rad)
ECARTS_MAX = 6             # angles entre les sources d'entrainement i et i + k, k = 1..ECARTS_MAX
# Modele reduit : tailles N essayees pour chaque methode
BASES_ROM = {"grassmann_2": (45, 60, 80), "grassmann_3": (45, 60, 80), "paire": (45, 60, 80, 150),
             "globale": (80, 150, 300, 500)}
SOURCES_TEMPS = 5          # sources de test chronometrees (mediane), sur un seul thread
REPETITIONS_TEMPS = 3      # ... meilleur temps sur plusieurs essais
SORTIE = "grassmann_wave_equation_results"
COULEURS = {"propre": "k", "grassmann_2": "tab:red", "grassmann_3": "tab:orange", "voisin": "tab:gray",
            "paire": "tab:brown", "globale": "tab:blue"}


# ============================================================ bases et erreur de projection
def pod_groups(S, w, k):
    """Une base POD par groupe de k sources d'entrainement consecutives ; S : snapshots (ddl, source, instant). k = 1 :
    bases locales, k = 2 : paires, k = nombre de sources : une seule base, la globale."""
    return [cw.pod_svd(S[:, i:i + k].reshape(len(S), -1), w)[0] for i in range(S.shape[1] - k + 1)]


def build_bases(S, w):
    """Construit les bases POD a partir des snapshots d'entrainement S (ddl, source, instant). Retourne (locales,
    paires, globale) : une base par source, une par couple de sources voisines, et une seule pour toutes les sources."""
    return pod_groups(S, w, 1), pod_groups(S, w, 2), pod_groups(S, w, S.shape[1])[0][:, :max(N_BASES)]


def left_node(x_train, x):
    """Numero i de la source d'entrainement telle que x soit entre x_train[i] et x_train[i + 1]."""
    return int(np.clip(np.searchsorted(x_train, x), 1, x_train.size - 1)) - 1


def projection_errors(Phi, S, w, sizes):
    """Mesure ce que la base Phi ne represente pas : erreur de projection de S (ddl, instant) sur les N premiers modes
    de Phi, pour chaque N de sizes (nan si Phi a moins de N modes). Pythagore : ||S - P S||^2 = ||S||^2 - ||Phi^T W
    S||^2, erreur fiable jusqu'a ~1e-8."""
    total = np.sum(w[:, None] * S ** 2)
    kept = np.cumsum(np.sum((Phi.T @ (w[:, None] * S)) ** 2, axis=1))
    return np.array([np.sqrt(max(total - kept[n - 1], 0.0) / total) if n <= kept.size else np.nan for n in sizes])


def compute_errors(snapshots, w, x_sources, train, test, bases, batch):
    """Simule chaque source de test et calcule l'erreur de projection de ses champs sur toutes les bases a comparer.
    Retourne {methode: tableau (N de N_BASES, source de test)} ; nan : base inexistante ou interpolation refusee."""
    local, pairs, glob = bases
    x_train = x_sources[train]
    sizes = [n for n in N_BASES if n < local[0].shape[1]]             # tailles possibles pour une base locale
    # Un interpolateur par nombre de voisins k et par taille N : toutes les bases interpolees ont la meme taille
    interps = {(k, n): GrassmannInterpolator(x_train, [Phi[:, :n] for Phi in local], w, n_nodes=k, margin=MARGE)
               for k in NOEUDS for n in sizes}
    methods = ["propre", *(f"grassmann_{k}" for k in NOEUDS), "voisin", "paire", "globale"]
    err = {m: np.full((len(N_BASES), test.size), np.nan) for m in methods}
    for start in range(0, test.size, batch):
        U = snapshots(test[start:start + batch])
        for b in range(U.shape[1]):
            S, j = U[:, b], start + b
            x = x_sources[test[j]]
            # Source d'entrainement la plus proche, et intervalle d'entrainement qui contient x
            nearest = np.argmin(np.abs(x_train - x))
            left = left_node(x_train, x)
            # Bases emboitees : une seule projection donne l'erreur pour toutes les tailles N
            for m, Phi in (("propre", cw.pod_svd(S, w)[0]), ("voisin", local[nearest]), ("paire", pairs[left]),
                           ("globale", glob)):
                err[m][:, j] = projection_errors(Phi, S, w, N_BASES)
            # Bases interpolees en x : une par taille N (nan si les bases voisines sont trop eloignees)
            for (k, n), interp in interps.items():
                try:
                    err[f"grassmann_{k}"][N_BASES.index(n), j] = projection_errors(interp(x), S, w, [n])[0]
                except GrassmannDomainError:
                    pass
        print(f"  {start + U.shape[1]}/{test.size} sources de test")
    return err


def summarize(err):
    """Resume les erreurs sur les sources de test : {methode: tableau (N, 3)}, colonnes = pire erreur, erreur moyenne et
    nombre de sources de test ou la base existe."""
    def stats(e):
        """(max, moyenne, nombre) des erreurs definies."""
        e = e[np.isfinite(e)]
        return (e.max(), e.mean(), e.size) if e.size else (np.nan, np.nan, 0)

    return {m: np.array([stats(row) for row in e]) for m, e in err.items()}


def largest_angles(local, w, n, step=1):
    """Plus grand angle principal entre les bases locales i et i + step, tronquees a n modes, pour chaque i : proche de
    0, les deux espaces se ressemblent ; proche de pi/2, une direction de l'un est absente de l'autre."""
    return np.array([principal_angles(P[:, :n], Q[:, :n], w)[-1] for P, Q in zip(local, local[step:])])


def print_table(stats, n_test):
    """Affiche le tableau des erreurs (une ligne par N, une colonne par methode) et les interpolations refusees."""
    print(f"\nErreur de projection sur les {n_test} sources de test : pire cas (moyenne)")
    print(f"{'N':>5s}" + "".join(f"{m:>21s}" for m in stats))
    for j, n in enumerate(N_BASES):
        cells = (stats[m][j] for m in stats)
        print(f"{n:5d}" + "".join(f"{f'{worst:.2e} ({mean:.1e})' if count else '-':>20s}"
                                  + ("*" if 0 < count < n_test else " ") for worst, mean, count in cells))
    print("- : base inexistante (N trop grand) ou toutes les interpolations refusees")
    print("* : interpolations refusees, pire cas et moyenne sur les sources acceptees seulement :")
    for m, st in stats.items():
        partial_n = [f"N = {n} : {int(c)}" for n, c in zip(N_BASES, st[:, 2]) if 0 < c < n_test]
        if partial_n:
            print(f"    {m} : " + ", ".join(partial_n) + f" acceptees sur {n_test}")


def write_csv(path, stats):
    """Ecrit le meme tableau dans resultats.csv ; n_sources : nombre de sources de test prises en compte."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["N"] + [f"{m}_{col}" for m in stats for col in ("pire", "moyenne", "n_sources")])
        for j, n in enumerate(N_BASES):
            out.writerow([n] + [f"{v:.6e}" if i < 2 else int(v) for m in stats for i, v in enumerate(stats[m][j])])


# ============================================================ modele reduit complet
def split_problem(p, iF, iR):
    """Decoupe les operateurs SEM entre iF (partie gardee en SEM, eventuellement vide) et iR (partie reduite). R, m, s,
    ft et dt sont ceux de la partie SEM : cet objet remplace `p` pour cw.Leapfrog."""
    R_FR = p.R[iF][:, iR]
    interface = np.flatnonzero(np.diff(R_FR.indptr))           # noeuds de iF couples a iR
    return SimpleNamespace(iF=iF, iR=iR, R=p.R[iF][:, iF], m=p.m[iF], s=p.s[iF], ft=p.ft, dt=p.dt, interface=interface,
                           R_FR=R_FR[interface], R_RR=p.R[iR][:, iR], m_R=p.m[iR], s_R=p.s[iR])


def project_operators(part, Q):
    """Hors ligne : raideur, masse, amortissement et couplage de la partie reduite, projetes sur les colonnes de Q."""
    return (Q.T @ (part.R_RR @ Q), Q.T @ (part.m_R[:, None] * Q), Q.T @ (part.s_R[:, None] * Q),
            np.asarray(part.R_FR @ Q))


def reduce_operators(projected, dt, Y):
    """Modele reduit pour la base Phi = Q Y, a partir des operateurs projetes sur Q : aucun calcul sur les ddl.
    Memes formules que cw.Hybrid : Psi = Q Z engendre le meme espace que Phi, avec Psi^T R Psi = I. `inv` est
    dt^2 (M + dt/2 S)^-1 reduit, qui multiplie les sources."""
    R, M, S, G = projected
    L = np.linalg.cholesky(Y.T @ R @ Y)
    Z = np.ascontiguousarray(sla.solve_triangular(L, Y.T, lower=True).T)
    M, S, G = Z.T @ M @ Z, Z.T @ S @ Z, G @ Z
    A, inv = reduced_row_operators(M, S, np.eye(len(M)), dt, 0, len(M))
    return SimpleNamespace(Z=Z, G=G, A=A, inv=inv, C=inv @ G.T, M=sla.cho_factor(M))


class OnlineModel(cw.Hybrid):
    """cw.Hybrid pour une nouvelle source g (ddl, 1), avec des operateurs reduits deja calcules (reduce_operators) : il
    ne reste qu'a projeter la source. La boucle en temps (advance) est celle de cw.Hybrid."""

    def __init__(self, part, Q, red, g):
        self.iF, self.iR, self.ft, self.N = part.iF, part.iR, part.ft, len(red.A)
        self.Q, self.Z, self.interface = Q, red.Z, part.interface
        self.A, self.C, self.G = red.A, red.C, red.G
        gr = red.Z.T @ (Q.T @ g[part.iR])
        self.B = red.inv @ gr
        self.x = np.zeros((2 * self.N, g.shape[1]))            # [a^n ; a^{n-1}], depart au repos
        self.x[self.N:] = 0.5 * part.dt ** 2 * part.ft[0] * sla.cho_solve(red.M, gr)
        self.sem = cw.Leapfrog(part, g[part.iF])
        self.to_interface = part.dt ** 2 / self.sem.plus[self.interface, None]

    def snapshots(self, steps):
        """Avance jusqu'au dernier pas de `steps` et retourne les champs complets a ces pas : (ddl, instant)."""
        u_F, a = [], []
        for n in range(steps[-1]):
            self.advance(n)
            if n + 1 in steps:
                u_F.append(self.sem.u[:, 0].copy())
                a.append(self.x[:self.N, 0].copy())
        u = np.empty((self.iF.size + self.iR.size, len(steps)))
        u[self.iF], u[self.iR] = np.stack(u_F, axis=1), self.Q @ (self.Z @ np.stack(a, axis=1))
        return u


def prepare_online(part, x_train, w, method, n, bases):
    """Tous les precalculs d'une methode a la taille n. bases : les locales pour grassmann_k, sinon les paires ou la
    globale (liste d'une seule base). Retourne online(x) -> (Q, operateurs reduits) pour une source en x."""
    bases = [np.ascontiguousarray(Phi[:, :n]) for Phi in bases]
    if method.startswith("grassmann"):
        interp = CompactGrassmannInterpolator(x_train, bases, w, n_nodes=int(method.split("_")[1]), margin=MARGE,
                                              precompute=lambda Q: project_operators(part, Q))
        interp.prepare()

        def online(x):
            """Interpole la base en x, puis forme ses operateurs reduits."""
            Y, block = interp.coordinates(x)
            return block.Q, reduce_operators(block.data, part.dt, Y)
    else:
        models = [(Phi, reduce_operators(project_operators(part, Phi), part.dt, np.eye(n))) for Phi in bases]

        def online(x):
            """Choisit le modele precalcule : celui de l'intervalle qui contient x, ou le seul."""
            return models[left_node(x_train, x) if len(models) > 1 else 0]
    return online


def rom_errors(p, part, online, U):
    """Erreur relative du modele reduit, domaine entier, pour chaque source de test ; U : champs SEM (ddl, source,
    instant). nan : interpolation refusee."""
    err = np.full(p.test.size, np.nan)
    for j, s in enumerate(p.test):
        try:
            model = OnlineModel(part, *online(p.x_sources[s]), p.g[:, [s]])
        except GrassmannDomainError:
            continue
        ref = U[:, j]
        err[j] = np.sqrt(np.sum(p.w @ (model.snapshots(p.snap) - ref) ** 2) / np.sum(p.w @ ref ** 2))
    return err


def measure_time(p, build):
    """Temps (preparation, pas de temps) d'une source, en secondes ; build(s) construit le modele de la source s. Un
    seul thread ; meilleur essai de chaque source, puis mediane sur SOURCES_TEMPS sources de test (celles qui ne sont
    pas refusees)."""
    times = []
    with threadpool_limits(1):
        for s in p.test[np.linspace(0, p.test.size - 1, SOURCES_TEMPS).astype(int)]:
            trials = []
            for _ in range(REPETITIONS_TEMPS):
                t0 = time.perf_counter()
                try:
                    model = build(s)
                except GrassmannDomainError:
                    break
                t1 = time.perf_counter()
                for n in range(p.nsteps):
                    model.advance(n)
                trials.append((t1 - t0, time.perf_counter() - t1))
            if trials:
                times.append(min(trials, key=sum))
    return np.median(times, axis=0) if times else np.full(2, np.nan)


def study_rom(p, batch):
    """Modele reduit complet : erreur sur toutes les sources de test et temps de calcul, pour chaque configuration,
    methode et taille de BASES_ROM. Retourne (lignes de modele_reduit.csv, temps du SEM complet pour une source)."""
    t0 = time.perf_counter()
    S = cw.simulate_snapshots(p, p.g[:, p.train])
    t_train = time.perf_counter() - t0
    U = np.concatenate([cw.simulate_snapshots(p, p.g[:, p.test[i:i + batch]]) for i in range(0, p.test.size, batch)], 1)
    t_sem = measure_time(p, lambda s: cw.Leapfrog(p, p.g[:, [s]])).sum()
    x_train, rows = p.x_sources[p.train], []
    for config, (iF, iR) in p.configs.items():
        part, w = split_problem(p, iF, iR), p.w[iR]
        pods = {}                                              # {k: (bases POD par groupe de k sources, temps)}
        for method, sizes in BASES_ROM.items():
            k = {"paire": 2, "globale": p.train.size}.get(method, 1)
            if k not in pods:
                t0 = time.perf_counter()
                bases = pod_groups(S[iR], w, k)
                pods[k] = bases, time.perf_counter() - t0
            bases, t_pod = pods[k]
            for n in sizes:
                if n > bases[0].shape[1]:
                    continue
                t0 = time.perf_counter()
                online = prepare_online(part, x_train, w, method, n, bases)
                offline = t_train + t_pod + time.perf_counter() - t0
                err = rom_errors(p, part, online, U)
                t_base, t_steps = measure_time(
                    p, lambda s: OnlineModel(part, *online(p.x_sources[s]), p.g[:, [s]]))
                worst, mean, count = summarize({method: err[None]})[method][0]
                t = t_base + t_steps
                rows.append(dict(configuration=config, methode=method, N=n, erreur_pire_cas=worst, erreur_moyenne=mean,
                                 n_sources=int(count), t_preparation_s=t_base, t_pas_de_temps_s=t_steps, t_total_s=t,
                                 acceleration=t_sem / t, hors_ligne_s=offline,
                                 rentable_a_partir_de_sources=int(np.ceil(offline / (t_sem - t))) if t < t_sem
                                 else "jamais"))
                print(f"  {config}, {method}, N = {n} : fait")
    return rows, t_sem


def print_rom(rows, t_sem, n_test):
    """Affiche le tableau du modele reduit, puis la base la plus rapide de chaque methode pour chaque tolerance."""
    for config in dict.fromkeys(r["configuration"] for r in rows):
        mine = [r for r in rows if r["configuration"] == config]
        print(f"\n=== Modele reduit, {config} : {n_test} sources de test ; SEM complet {1e3 * t_sem:.1f} ms par source "
              "===")
        print(f"{'methode':>12s} {'N':>4s} {'pire cas':>10s} {'moyenne':>9s} {'prepar.':>9s} {'pas':>9s} {'total':>9s} "
              f"{'gain':>7s} {'hors ligne':>11s}  rentable a partir de")
        for r in mine:
            mark = "*" if r["n_sources"] < n_test else " "
            print(f"{r['methode']:>12s} {r['N']:4d} {r['erreur_pire_cas']:9.2e}{mark} {r['erreur_moyenne']:9.2e} "
                  f"{1e3 * r['t_preparation_s']:6.1f} ms {1e3 * r['t_pas_de_temps_s']:6.1f} ms "
                  f"{1e3 * r['t_total_s']:6.1f} ms {r['acceleration']:5.1f} x {r['hors_ligne_s']:9.1f} s  "
                  f"{r['rentable_a_partir_de_sources']}" + (" sources" if r["t_total_s"] < t_sem else ""))
        if any(r["n_sources"] < n_test for r in mine):
            print("* : interpolations refusees, erreurs sur les sources acceptees seulement : " + ", ".join(
                f"{r['methode']} N = {r['N']} : {r['n_sources']}" for r in mine if r["n_sources"] < n_test)
                + f" sur {n_test}")
        print("Base la plus rapide dont le pire cas est <= tolerance, sans aucun refus :")
        for tol in cw.TOLERANCES:
            best = []
            for method in BASES_ROM:
                good = [r for r in mine if r["methode"] == method and r["n_sources"] == n_test
                        and r["erreur_pire_cas"] <= tol]
                r = min(good, key=lambda r: r["t_total_s"]) if good else None
                best.append(f"{method} " + (f"N = {r['N']}, {1e3 * r['t_total_s']:.1f} ms" if r else "-"))
            print(f"  {tol:g} : " + " ; ".join(best))


# ============================================================ figures
def save_figure(fig, axes, path):
    """Ajoute grille et legende a chaque panneau, enregistre la figure et la ferme."""
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_error_vs_n(path, stats, n_test):
    """erreur_N.png : pire erreur selon la taille N, une courbe par methode."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sizes = np.array(N_BASES)
    for m, st in stats.items():
        line, = ax.loglog(sizes, st[:, 0], "o-", color=COULEURS.get(m), label=m)
        refused = (st[:, 2] > 0) & (st[:, 2] < n_test)
        ax.plot(sizes[refused], st[refused, 0], "o", color=line.get_color(), mfc="white")
    ax.set_xlabel("N")
    ax.set_ylabel("erreur de projection (pire cas, sources de test)")
    ax.set_title("marqueur creux : pire cas sans les interpolations refusees", fontsize=9)
    save_figure(fig, [ax], path)


def plot_error_vs_position(path, err, x_sources, train, test):
    """erreur_position.png : erreur de chaque source de test selon x_s, a N = N_FIGURE."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m, e in err.items():
        ax.semilogy(x_sources[test], e[N_BASES.index(N_FIGURE)], ".-", ms=3, lw=0.8, color=COULEURS.get(m), label=m)
    for x in x_sources[train]:
        ax.axvline(x, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel("x_s (m) ; traits verticaux : sources d'entrainement")
    ax.set_ylabel("erreur de projection")
    ax.set_title(f"N = {N_FIGURE}")
    save_figure(fig, [ax], path)


def plot_angles(path, local, w, dx, lam):
    """angles.png : plus grand angle principal entre bases locales, selon N (sources voisines) et selon l'ecart (N =
    N_FIGURE)."""
    sizes = [n for n in N_BASES if n < local[0].shape[1]]
    steps = range(1, min(ECARTS_MAX, len(local) - 1) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, abscissa, angles in (
            (axes[0], sizes, [largest_angles(local, w, n) for n in sizes]),
            (axes[1], [k * dx / lam for k in steps], [largest_angles(local, w, N_FIGURE, k) for k in steps])):
        ax.plot(abscissa, [np.median(v) for v in angles], "o-", color="tab:red", label="mediane")
        ax.plot(abscissa, [np.max(v) for v in angles], "o--", color="tab:red", label="max")
        ax.axhline(np.pi / 2, color="k", ls=":", label="pi/2")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("plus grand angle principal (rad)")
    axes[0].set_title(rf"sources voisines (ecart {dx:.1f} m = {dx / lam:.2f} $\lambda_0$)")
    axes[1].set_xlabel(r"ecart entre sources / $\lambda_0$")
    axes[1].set_title(f"N = {N_FIGURE}")
    save_figure(fig, axes, path)


def plot_error_vs_cost(path, rows, t_sem, n_test):
    """erreur_cout.png : pire erreur du modele reduit selon le temps par source, une courbe par methode (N ecrit a cote
    de chaque point) et un panneau par configuration. En bas a gauche : rapide et precis."""
    configs = list(dict.fromkeys(r["configuration"] for r in rows))
    fig, axes = plt.subplots(1, len(configs), figsize=(6.5 * len(configs), 5.5), sharey=True, squeeze=False)
    for ax, config in zip(axes[0], configs):
        for method in BASES_ROM:
            mine = [r for r in rows if r["configuration"] == config and r["methode"] == method]
            t, e = [1e3 * r["t_total_s"] for r in mine], [r["erreur_pire_cas"] for r in mine]
            ax.loglog(t, e, "-", color=COULEURS[method])
            for r, ti, ei in zip(mine, t, e):
                ax.plot(ti, ei, "o", color=COULEURS[method], mfc=None if r["n_sources"] == n_test else "white")
                ax.annotate(str(r["N"]), (ti, ei), xytext=(5, 4), textcoords="offset points", fontsize=8,
                            color=COULEURS[method])
            ax.plot([], [], "o-", color=COULEURS[method], label=method)
        ax.axvline(1e3 * t_sem, color="k", ls=":", label="SEM complet")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("temps en ligne par source (ms)")
        ax.set_title(config + (" ; marqueur creux : interpolations refusees exclues"
                               if any(r["n_sources"] < n_test for r in rows) else ""), fontsize=9)
    axes[0, 0].set_ylabel("erreur du modele reduit (pire cas, sources de test)")
    save_figure(fig, axes[0], path)


def study_projection(p, a):
    """Erreur de projection : bases d'entrainement, erreurs sur les sources de test, tableau et figures."""
    # On ne garde que les ddl etudies (hors region SEM, ou tous)
    idx = p.idx_R if PARTIE == "reste" else np.arange(p.free.size)
    w, x_sources, train, test = p.w[idx], p.x_sources, p.train, p.test

    def snapshots(sources):
        """Champs (ddl, source, instant) des sources demandees."""
        return cw.simulate_snapshots(p, p.g[:, sources])[idx]

    bases = build_bases(snapshots(train), w)
    err = compute_errors(snapshots, w, x_sources, train, test, bases, a.taille_lot)
    stats = summarize(err)
    print_table(stats, test.size)
    write_csv(a.output / "resultats.csv", stats)
    plot_error_vs_n(a.output / "erreur_N.png", stats, test.size)
    plot_error_vs_position(a.output / "erreur_position.png", err, x_sources, train, test)
    plot_angles(a.output / "angles.png", bases[0], w, np.diff(x_sources[train]).mean(), p.lam)


def run(a):
    """Etude complete : projection, puis modele reduit."""
    p = cw.build_problem(a)
    study_projection(p, a)
    print("\nModele reduit complet")
    rows, t_sem = study_rom(p, a.taille_lot)
    print_rom(rows, t_sem, p.test.size)
    cw.write_csv(a.output / "modele_reduit.csv", rows)
    plot_error_vs_cost(a.output / "erreur_cout.png", rows, t_sem, p.test.size)
    print(f"\nFigures et donnees : {a.output.resolve()}")


if __name__ == "__main__":
    args = cw.parse_args(sortie=SORTIE)
    args.output /= f"n_train_{args.n_train}"           # un sous-dossier par nombre de sources d'entrainement
    cw.run_logged(run, args)
