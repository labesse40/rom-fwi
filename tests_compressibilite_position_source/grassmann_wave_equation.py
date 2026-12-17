r"""Bases locales interpolees sur la variete de Grassmann pour l'equation des ondes, parametre = position x_s de la
source. Le probleme est celui de compressibilite_wave_equation.py.

Bases comparees, a taille N egale :
    propre        POD de la source de test elle-meme : la meilleure erreur possible, mais il faut l'avoir simulee ;
    grassmann_k   bases locales des k sources d'entrainement les plus proches, interpolees (grassmann.py) ; si elles
                  sont trop eloignees (k > 2), repli sur les 2 voisins qui encadrent la source ;
    voisin        base locale de la source d'entrainement la plus proche ;
    paire         POD des snapshots des deux sources voisines reunis ;
    globale       POD des snapshots de toutes les sources d'entrainement.

1. Erreur de projection : les bases representent-elles bien les champs des sources de test ? Sur tous les snapshots
   d'une source,
       err_proj = sqrt( sum_k ||u(t_k) - P u(t_k)||_w^2 / sum_k ||u(t_k)||_w^2 ),   P = Phi Phi^T diag(w),
   u : SEM complet ; P u : sa meilleure approximation dans la base Phi (il faut donc connaitre u, aucun modele reduit
   n'est resolu). Calculee hors de la region SEM (PARTIE). ||v||_w^2 = sum_i w_i v_i^2, avec w = W, poids de quadrature
   GLL (norme L2 : sum_i W_i v_i^2 ~ integrale de v^2), ou w = M = W / c^2 (--produit-scalaire).
2. Modele reduit complet, avec grassmann_k, paire et globale, dans les deux configurations de
   compressibilite_wave_equation.py ("region_SEM+reduit" et "POD_seul") : erreur err_reduit, definie en tete de cet
   autre script (meme formule, la solution du modele reduit a la place de P u, sur le domaine entier ; a ne pas comparer
   directement a err_proj), et temps de calcul pour une nouvelle source. Ce temps en ligne comprend :
       grassmann_k       interpolation, operateurs reduits, projection de la source, pas de temps ;
       paire, globale    projection de la source, pas de temps (les operateurs reduits sont calcules a l'avance).
   Il ne comprend pas la reconstruction du champ sur tous les ddl. Hors ligne : simulations d'entrainement, POD et tous
   les precalculs.

3. Avec --frequences, a la place de 1 et 2 : erreur de projection selon la frequence f0 de l'ondelette. La region SEM,
   les sources et la duree sont les memes a toutes les frequences. Au-dessus de --f0 (frequence de reference), le
   maillage et les snapshots sont raffines, pour garder au moins autant de noeuds par longueur d'onde et de snapshots
   par periode.

    python grassmann_wave_equation.py
    python grassmann_wave_equation.py --n-train 40
    python grassmann_wave_equation.py --frequences                (celles de FREQUENCES)
    python grassmann_wave_equation.py --frequences 5 15 30

Les options du probleme sont celles de compressibilite_wave_equation.py (celles qui ne concernent que ses methodes, ses
temps ou ses GIF sont sans effet ici). Resultats dans grassmann_wave_equation_results/n_train_<--n-train>/ (--output
remplace grassmann_wave_equation_results, le sous-dossier reste) :
    projection       erreur_N.png, energie_cumulee.png, erreur_position.png, angles.png, resultats.csv ;
    modele reduit    erreur_cout.png, modele_reduit.csv ;
    frequence        erreur_frequence.png, erreur_frequence.csv, execution_frequence.log (avec --frequences) ;
    execution.log    tout ce qui s'affiche.
Tests : pytest test_grassmann.py
"""
import argparse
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
from grassmann import CompactGrassmannInterpolator, principal_angles
from utilities2D.solvers.rom import reduced_row_operators

PARTIE = "reste"           # projection ; "reste" : bases et erreurs hors de la region SEM ; "tout" : domaine entier
N_BASES = (5, 10, 20, 30, 40, 45, 60, 80, 150, 300, 500, 800, 1000)   # une base locale a au plus N_SNAPSHOTS modes
N_FIGURE = 45              # taille N (prise dans N_BASES) de erreur_position.png et des angles selon l'ecart
NOEUDS = (2, 4, 6)         # nombres k de sources voisines interpolees
MARGE = 0.0                # angles principaux acceptes jusqu'a pi/2 - MARGE (rad) ; 0 : l'interpolation a 2 voisins est
                           # toujours possible, donc le repli aussi ; > 0 : le calcul peut s'arreter sur une erreur
ECARTS_MAX = 6             # angles entre les sources d'entrainement i et i + k, k = 1..ECARTS_MAX
# Etude en frequence (--frequences)
FREQUENCES = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)       # frequences centrales f0 (Hz)
N_FREQUENCE = (5, 10, 20, 30, 45, 60, 80, 100, 120, 150, 200, 300, 500, 800)   # tailles N essayees, dont N_FIGURE
TOL_FREQUENCE = 5e-2       # erreur a atteindre pour le panneau "plus petit N"
# Modele reduit : tailles N essayees pour chaque methode
BASES_ROM = {"grassmann_2": (45, 60, 80), "grassmann_4": (45, 60, 80), "grassmann_6": (45, 60, 80),
             "paire": (45, 60, 80, 150), "globale": (80, 150, 300, 500)}
SOURCES_TEMPS = 5          # sources de test chronometrees (mediane), sur un seul thread
REPETITIONS_TEMPS = 3      # ... meilleur temps sur plusieurs essais
SORTIE = "grassmann_wave_equation_results"
# Axe y de erreur_N.png et erreur_position.png
ERREUR_PROJECTION = ("erreur espace-temps relative de projection, "
                     + {"reste": "hors region SEM", "tout": "domaine entier"}[PARTIE])
COULEURS = {"propre": "k", "grassmann_2": "tab:red", "grassmann_4": "tab:orange", "grassmann_6": "tab:purple",
            "voisin": "tab:gray", "paire": "tab:brown", "globale": "tab:blue"}


# ============================================================ bases et erreur de projection
def pod_groups(S, w, k):
    """Une POD par groupe de k sources d'entrainement consecutives ; S : snapshots (ddl, source, instant). k = 1 : bases
    locales, k = 2 : paires, k = nombre de sources : une seule base, la globale. Retourne (bases, valeurs singulieres),
    deux listes d'un element par groupe."""
    pods = [cw.pod_svd(S[:, i:i + k].reshape(len(S), -1), w) for i in range(S.shape[1] - k + 1)]
    return [Phi for Phi, _ in pods], [sigma for _, sigma in pods]


def build_bases(S, w):
    """Construit les bases POD a partir des snapshots d'entrainement S (ddl, source, instant). Retourne (locales,
    paires, globale), soit une base par source, une par couple de sources voisines et une seule pour toutes les sources,
    puis {"locale", "paire", "globale": valeurs singulieres de chaque groupe}."""
    (local, s_local), (pairs, s_pairs), (glob, s_glob) = (pod_groups(S, w, k) for k in (1, 2, S.shape[1]))
    return (local, pairs, glob[0][:, :max(N_BASES)]), {"locale": s_local, "paire": s_pairs, "globale": s_glob}


def left_node(x_train, x):
    """Numero i de la source d'entrainement telle que x soit entre x_train[i] et x_train[i + 1]."""
    return int(np.clip(np.searchsorted(x_train, x), 1, x_train.size - 1)) - 1


def captured_errors(C, total, sizes):
    """Erreur de projection sur les N premiers vecteurs d'une base orthonormee, pour chaque N de sizes (nan si la base a
    moins de N vecteurs). C (vecteur, instant) : coefficients des snapshots sur la base ; total = ||S||^2. Pythagore :
    ||S - P S||^2 = ||S||^2 - ||C||^2, erreur fiable jusqu'a ~1e-8."""
    kept = np.cumsum(np.sum(C ** 2, axis=1))
    return np.array([np.sqrt(max(total - kept[n - 1], 0.0) / total) if n <= kept.size else np.nan for n in sizes])


def projection_errors(Phi, S, w, sizes):
    """Mesure ce que la base Phi ne represente pas : erreur de projection de S (ddl, instant) sur les N premiers modes
    de Phi, pour chaque N de sizes."""
    return captured_errors(Phi.T @ (w[:, None] * S), np.sum(w[:, None] * S ** 2), sizes)


def compute_errors(snapshots, w, x_sources, train, test, bases, batch, n_bases=N_BASES):
    """Simule chaque source de test et calcule l'erreur de projection de ses champs sur toutes les bases a comparer.
    Retourne {methode: tableau (N de n_bases, source de test)} ; nan : base inexistante (N trop grand)."""
    local, pairs, glob = bases
    x_train = x_sources[train]
    sizes = [n for n in n_bases if n < local[0].shape[1]]             # tailles possibles pour une base locale
    # Un interpolateur par nombre de voisins k : toutes les bases interpolees ont la meme taille
    interps = {k: CompactGrassmannInterpolator(x_train, [Phi[:, :max(sizes)] for Phi in local], w, n_nodes=k,
                                               margin=MARGE, fallback=True) for k in NOEUDS}
    methods = ["propre", *(f"grassmann_{k}" for k in NOEUDS), "voisin", "paire", "globale"]
    err = {m: np.full((len(n_bases), test.size), np.nan) for m in methods}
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
                err[m][:, j] = projection_errors(Phi, S, w, n_bases)
            # Bases interpolees en x, Q Y : une par taille N, mais S n'est projete qu'une fois, sur Q
            WS = w[:, None] * S
            total = np.sum(WS * S)
            for k, interp in interps.items():
                coordinates, block = interp.coordinates_by_size(x, sizes)
                C = block.Q.T @ WS
                for n, Y in zip(sizes, coordinates):
                    err[f"grassmann_{k}"][n_bases.index(n), j] = captured_errors(Y.T @ C, total, [n])[0]
        print(f"  {start + U.shape[1]}/{test.size} sources de test")
    for k, interp in interps.items():
        for n, positions in interp.fallbacks_by_size.items():
            if positions:
                print(f"  grassmann_{k}, N = {n} : repli sur 2 voisins pour {len(positions)} sources")
    return err


def summarize(err):
    """Resume les erreurs sur les sources de test : {methode: tableau (N, 2)}, colonnes = pire erreur et erreur moyenne
    (nan si la base n'existe pas)."""
    return {m: np.stack([e.max(axis=1), e.mean(axis=1)], axis=1) for m, e in err.items()}


def largest_angles(local, w, n, step=1):
    """Plus grand angle principal entre les bases locales i et i + step, tronquees a n modes, pour chaque i : proche de
    0, les deux espaces se ressemblent ; proche de pi/2, une direction de l'un est absente de l'autre."""
    return np.array([principal_angles(P[:, :n], Q[:, :n], w)[-1] for P, Q in zip(local, local[step:])])


def print_table(stats, n_test):
    """Affiche le tableau des erreurs (une ligne par N, une colonne par methode) ; - : base inexistante."""
    print(f"\nErreur de projection sur les {n_test} sources de test : pire cas (moyenne)")
    print(f"{'N':>5s}" + "".join(f"{m:>21s}" for m in stats))
    for j, n in enumerate(N_BASES):
        cells = (stats[m][j] for m in stats)
        print(f"{n:5d}" + "".join(f"{'-' if np.isnan(worst) else f'{worst:.2e} ({mean:.1e})':>21s}"
                                  for worst, mean in cells))


def results_rows(stats):
    """Lignes de resultats.csv : le meme tableau, une ligne par N."""
    return [dict(N=n, **{f"{m}_{col}": v for m in stats for col, v in zip(("pire", "moyenne"), stats[m][j])})
            for j, n in enumerate(N_BASES)]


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
                                              precompute=lambda Q: project_operators(part, Q), fallback=True)
        interp.prepare()

        def online(x):
            """Interpole la base en x, puis forme ses operateurs reduits."""
            Y, block = interp.coordinates(x)
            return block.Q, reduce_operators(block.data, part.dt, Y)
        online.fallbacks = interp.fallbacks                    # positions x traitees avec 2 voisins seulement
    else:
        models = [(Phi, reduce_operators(project_operators(part, Phi), part.dt, np.eye(n))) for Phi in bases]

        def online(x):
            """Choisit le modele precalcule : celui de l'intervalle qui contient x, ou le seul."""
            return models[left_node(x_train, x) if len(models) > 1 else 0]
    return online


def rom_errors(p, part, online, U):
    """Erreur relative du modele reduit, domaine entier, pour chaque source de test ; U : champs SEM (ddl, source,
    instant)."""
    err = np.empty(p.test.size)
    for j, s in enumerate(p.test):
        u, ref = OnlineModel(part, *online(p.x_sources[s]), p.g[:, [s]]).snapshots(p.snap), U[:, j]
        err[j] = np.sqrt(np.sum(p.w @ (u - ref) ** 2) / np.sum(p.w @ ref ** 2))
    return err


def measure_time(p, build):
    """Temps (preparation, pas de temps) d'une source, en secondes ; build(s) construit le modele de la source s. Un
    seul thread ; meilleur essai de chaque source, puis mediane sur SOURCES_TEMPS sources de test."""
    times = []
    with threadpool_limits(1):
        for s in p.test[np.linspace(0, p.test.size - 1, SOURCES_TEMPS).astype(int)]:
            trials = []
            for _ in range(REPETITIONS_TEMPS):
                t0 = time.perf_counter()
                model = build(s)
                t1 = time.perf_counter()
                for n in range(p.nsteps):
                    model.advance(n)
                trials.append((t1 - t0, time.perf_counter() - t1))
            times.append(min(trials, key=sum))
    return np.median(times, axis=0)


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
                bases = pod_groups(S[iR], w, k)[0]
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
                t = t_base + t_steps
                rows.append(dict(configuration=config, methode=method, N=n, erreur_pire_cas=err.max(),
                                 erreur_moyenne=err.mean(), n_replis=len(getattr(online, "fallbacks", ())),
                                 t_preparation_s=t_base, t_pas_de_temps_s=t_steps, t_total_s=t,
                                 acceleration=t_sem / t, hors_ligne_s=offline))
                print(f"  {config}, {method}, N = {n} : fait")
    return rows, t_sem


def print_rom(rows, t_sem, n_test):
    """Affiche le tableau du modele reduit, puis la base la plus rapide de chaque methode pour chaque tolerance."""
    for config in dict.fromkeys(r["configuration"] for r in rows):
        mine = [r for r in rows if r["configuration"] == config]
        print(f"\n=== Modele reduit, {config} : {n_test} sources de test ; SEM complet {1e3 * t_sem:.1f} ms par source "
              "===")
        print(f"{'methode':>12s} {'N':>4s} {'pire cas':>10s} {'moyenne':>9s} {'prepar.':>9s} {'pas':>9s} {'total':>9s} "
              f"{'gain':>7s} {'hors ligne':>11s}")
        for r in mine:
            print(f"{r['methode']:>12s} {r['N']:4d} {r['erreur_pire_cas']:10.2e} {r['erreur_moyenne']:9.2e} "
                  f"{1e3 * r['t_preparation_s']:6.1f} ms {1e3 * r['t_pas_de_temps_s']:6.1f} ms "
                  f"{1e3 * r['t_total_s']:6.1f} ms {r['acceleration']:5.1f} x {r['hors_ligne_s']:9.1f} s")
        if any(r["n_replis"] for r in mine):
            print("Repli sur 2 voisins : " + ", ".join(
                f"{r['methode']} N = {r['N']} : {r['n_replis']}" for r in mine if r["n_replis"]) + f" sur {n_test}")
        print("Base la plus rapide dont le pire cas est <= tolerance :")
        for tol in cw.TOLERANCES:
            best = []
            for method in BASES_ROM:
                good = [r for r in mine if r["methode"] == method and r["erreur_pire_cas"] <= tol]
                r = min(good, key=lambda r: r["t_total_s"]) if good else None
                best.append(f"{method} " + (f"N = {r['N']}, {1e3 * r['t_total_s']:.1f} ms" if r else "-"))
            print(f"  {tol:g} : " + " ; ".join(best))


# ============================================================ figures
def plot_error_vs_n(path, stats):
    """erreur_N.png : pire erreur selon la taille N, une courbe par methode."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m, st in stats.items():
        ax.loglog(N_BASES, st[:, 0], "o-", color=COULEURS.get(m), label=m)
    ax.set_xlabel("N")
    ax.set_ylabel(ERREUR_PROJECTION)
    ax.set_title("Pire source de test")
    cw.save_figure(fig, [ax], path)


def plot_energy(path, sigmas, err):
    """energie_cumulee.png : energie negligee avec N modes, 1 - E(N), ou E(N) = sum_{i<=N} sigma_i^2 / sum_i sigma_i^2.
    A gauche, snapshots d'entrainement : calculee avec les sigma_i de chaque POD, moyenne sur les groupes de sources.
    Aux sources d'entrainement, `propre`, `voisin` et grassmann_k sont la base locale : meme courbe.
    A droite, sources de test : err_proj^2, moyenne sur les sources. Une base interpolee n'a pas de sigma_i, mais pour
    `propre` err_proj^2 = 1 - E(N) : c'est la meme quantite, et la borne inferieure des autres methodes."""
    fig, (ax_train, ax_test) = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    names = {"locale": "locale (= propre, voisin, grassmann_k)"}
    for m, groups in sigmas.items():
        residual = np.mean([cw.residual_energy(s) for s in groups], axis=0)
        color = COULEURS["propre" if m == "locale" else m]
        ax_train.loglog(np.arange(1, residual.size + 1), residual, color=color, label=names.get(m, m))
        cw.mark_tolerances(ax_train, residual, color)
    for m, e in err.items():
        ax_test.loglog(N_BASES, np.mean(e ** 2, axis=1), "o-", ms=4, color=COULEURS[m], label=m)
    for ax in (ax_train, ax_test):
        cw.draw_tolerances(ax)
        ax.set(xlabel="N", ylim=(1e-15, 2))
    ax_train.set_ylabel("energie negligee 1 - E(N), moyenne")
    ax_train.set_title("Snapshots d'entrainement (valeurs singulieres)")
    ax_test.set_title("Sources de test (erreur de projection au carre)")
    cw.save_figure(fig, (ax_train, ax_test), path)


def plot_error_vs_position(path, err, x_sources, train, test):
    """erreur_position.png : erreur de chaque source de test selon x_s, a N = N_FIGURE."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m, e in err.items():
        ax.semilogy(x_sources[test], e[N_BASES.index(N_FIGURE)], ".-", ms=3, lw=0.8, color=COULEURS.get(m), label=m)
    for x in x_sources[train]:
        ax.axvline(x, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel("x_s (m) ; traits verticaux : sources d'entrainement")
    ax.set_ylabel(ERREUR_PROJECTION)
    ax.set_title(f"N = {N_FIGURE}")
    cw.save_figure(fig, [ax], path)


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
    cw.save_figure(fig, axes, path)


def plot_error_vs_cost(path, rows, t_sem):
    """erreur_cout.png : pire erreur du modele reduit selon le temps par source, une courbe par methode (N ecrit a cote
    de chaque point) et un panneau par configuration. En bas a gauche : rapide et precis."""
    configs = list(dict.fromkeys(r["configuration"] for r in rows))
    fig, axes = plt.subplots(1, len(configs), figsize=(6.5 * len(configs), 5.5), sharey=True, squeeze=False)
    for ax, config in zip(axes[0], configs):
        for method in BASES_ROM:
            mine = [r for r in rows if r["configuration"] == config and r["methode"] == method]
            t, e = [1e3 * r["t_total_s"] for r in mine], [r["erreur_pire_cas"] for r in mine]
            ax.loglog(t, e, "o-", color=COULEURS[method], label=method)
            for r, ti, ei in zip(mine, t, e):
                ax.annotate(str(r["N"]), (ti, ei), xytext=(5, 4), textcoords="offset points", fontsize=8,
                            color=COULEURS[method])
        ax.axvline(1e3 * t_sem, color="k", ls=":", label="SEM complet")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("temps en ligne par source (ms)")
        ax.set_title(f"Pire source de test, {config}")
    axes[0, 0].set_ylabel(cw.ERREUR_REDUIT)
    cw.save_figure(fig, axes[0], path)


def plot_error_vs_frequency(path, rows):
    """erreur_frequence.png, pire source de test : a gauche, erreur selon f0 a N = N_FIGURE ; a droite, plus petit N
    dont l'erreur est <= TOL_FREQUENCE (pas de point si aucun N essaye ne suffit). rows : lignes du CSV."""
    fig, (ax_err, ax_n) = plt.subplots(1, 2, figsize=(14, 5.5))
    frequencies = list(dict.fromkeys(r["f0"] for r in rows))
    for m in dict.fromkeys(r["methode"] for r in rows):
        mine = {f: [r for r in rows if r["methode"] == m and r["f0"] == f] for f in frequencies}
        fixed = [next(r["erreur_pire_cas"] for r in mine[f] if r["N"] == N_FIGURE) for f in frequencies]
        ax_err.semilogy(frequencies, fixed, "o-", color=COULEURS.get(m), label=m)
        needed = [smallest_size([r["N"] for r in mine[f]], [r["erreur_pire_cas"] for r in mine[f]], TOL_FREQUENCE)
                  for f in frequencies]
        ax_n.semilogy(frequencies, needed, "o-", color=COULEURS.get(m), label=m)
    ax_err.axhline(TOL_FREQUENCE, color="k", ls=":", lw=1)
    ax_err.set(xlabel="frequence centrale f0 (Hz)", ylabel=ERREUR_PROJECTION)
    ax_err.set_title(f"Pire source de test, N = {N_FIGURE}")
    ax_n.set(xlabel="frequence centrale f0 (Hz)", ylabel="taille de la base N")
    ax_n.set_title(f"Plus petit N dont l'erreur est <= {TOL_FREQUENCE:g} (pire source de test)")
    cw.save_figure(fig, (ax_err, ax_n), path)


# ============================================================ programme principal
def projection_data(p, batch, n_bases):
    """Bases d'entrainement et erreurs de projection sur les sources de test : (bases, valeurs singulieres, poids w,
    erreurs)."""
    # On ne garde que les ddl etudies (hors region SEM, ou tous)
    idx = p.idx_R if PARTIE == "reste" else np.arange(p.free.size)
    w = p.w[idx]

    def snapshots(sources):
        """Champs (ddl, source, instant) des sources demandees."""
        return cw.simulate_snapshots(p, p.g[:, sources])[idx]

    bases, sigmas = build_bases(snapshots(p.train), w)
    return bases, sigmas, w, compute_errors(snapshots, w, p.x_sources, p.train, p.test, bases, batch, n_bases)


def study_projection(p, a):
    """Erreur de projection : bases d'entrainement, erreurs sur les sources de test, tableau et figures."""
    bases, sigmas, w, err = projection_data(p, a.taille_lot, N_BASES)
    stats = summarize(err)
    print_table(stats, p.test.size)
    cw.write_csv(a.output / "resultats.csv", results_rows(stats))
    plot_error_vs_n(a.output / "erreur_N.png", stats)
    plot_energy(a.output / "energie_cumulee.png", sigmas, err)
    plot_error_vs_position(a.output / "erreur_position.png", err, p.x_sources, p.train, p.test)
    plot_angles(a.output / "angles.png", bases[0], w, np.diff(p.x_sources[p.train]).mean(), p.lam)


def at_frequency(a, f0, region):
    """Options du probleme a la frequence f0 : region SEM imposee, maillage et snapshots raffines si f0 > a.f0."""
    ratio = max(f0 / a.f0, 1.0)
    factor = int(np.ceil(ratio - 1e-9))                        # entier : la region reste calee sur les elements
    return argparse.Namespace(**{**vars(a), "f0": f0, "bloc": region, "y_separation": region[2],
                                 "elements": [factor * n for n in a.elements],
                                 "n_snapshots": int(np.ceil(ratio * a.n_snapshots - 1e-9))})


def smallest_size(sizes, errors, tol):
    """Plus petit N dont l'erreur est <= tol, interpole (en log-log) entre les tailles essayees ; nan si aucune."""
    good = np.flatnonzero(np.asarray(errors) <= tol)
    if good.size == 0:
        return np.nan
    i = good[0]
    if i == 0 or not np.isfinite(errors[i - 1]):
        return float(sizes[i])
    (e0, e1), (n0, n1) = np.log(errors[i - 1:i + 1]), np.log(sizes[i - 1:i + 1])
    return float(np.exp(n0 + (n1 - n0) * (np.log(tol) - e0) / (e1 - e0)))


def study_frequency(a):
    """Erreur de projection selon la frequence : une etude par frequence de a.frequences, puis tableau et figure."""
    print(f"Probleme de reference, f0 = {a.f0:g} Hz")
    region, rows = cw.build_problem(a).region, []
    for f0 in a.frequences:
        print(f"\n=== f0 = {f0:g} Hz ===")
        p = cw.build_problem(at_frequency(a, f0, region))
        for m, st in summarize(projection_data(p, a.taille_lot, N_FREQUENCE)[-1]).items():
            rows += [dict(f0=f0, methode=m, N=n, erreur_pire_cas=worst, erreur_moyenne=mean)
                     for n, (worst, mean) in zip(N_FREQUENCE, st)]
        cw.write_csv(a.output / "erreur_frequence.csv", rows)  # a chaque frequence : rien n'est perdu si on arrete
    plot_error_vs_frequency(a.output / "erreur_frequence.png", rows)
    print(f"\nErreur de projection, pire source de test, N = {N_FIGURE}")
    methods = list(dict.fromkeys(r["methode"] for r in rows))
    print(f"{'f0 (Hz)':>8s}" + "".join(f"{m:>13s}" for m in methods))
    for f0 in a.frequences:
        print(f"{f0:8g}" + "".join(f"{r['erreur_pire_cas']:13.2e}" for r in rows
                                   if r["f0"] == f0 and r["N"] == N_FIGURE))
    print(f"\nFigures et donnees : {a.output.resolve()}")


def run(a):
    """Etude complete : projection, puis modele reduit."""
    p = cw.build_problem(a)
    study_projection(p, a)
    print("\nModele reduit complet")
    rows, t_sem = study_rom(p, a.taille_lot)
    print_rom(rows, t_sem, p.test.size)
    cw.write_csv(a.output / "modele_reduit.csv", rows)
    plot_error_vs_cost(a.output / "erreur_cout.png", rows, t_sem)
    print(f"\nFigures et donnees : {a.output.resolve()}")


def parse_args(argv=None):
    """Options de compressibilite_wave_equation.py, plus --frequences (None si absente)."""
    mine = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mine.add_argument("--frequences", type=float, nargs="*")
    mine, others = mine.parse_known_args(argv)
    a = cw.parse_args(others, sortie=SORTIE)
    a.frequences = mine.frequences if mine.frequences is None else sorted(mine.frequences or FREQUENCES)
    a.output /= f"n_train_{a.n_train}"                     # un sous-dossier par nombre de sources d'entrainement
    return a


if __name__ == "__main__":
    args = parse_args()
    if args.frequences:
        cw.run_logged(study_frequency, args, "execution_frequence.log")   # garde le journal de l'etude complete
    else:
        cw.run_logged(run, args)
