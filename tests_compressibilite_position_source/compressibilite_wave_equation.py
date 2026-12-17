r"""Compressibilite de l'equation des ondes 2D : SEM pres des sources, modele reduit dans le reste du domaine.

    (1/c^2) u_tt - Delta u = g(x, y; x_s) ricker(t),   u = 0 en y = 0 (surface), ABC d'ordre 1 sur les 3 autres cotes

Le parametre est la position x_s de la source (gaussienne, a la profondeur SOURCE_Y).
    1. SEM complet pour N_TRAIN sources d'entrainement : N_SNAPSHOTS champs par source.
    2. Bases reduites Phi construites sur ces snapshots :
           svd     POD (erreur optimale sur l'entrainement) ;
           rsvd    POD par SVD randomisee (scikit-learn) ;
           qr      QR-MOR : Gram-Schmidt tronque du depot (MOR-TL d'ordre L = 0), seuils EPS_QR ;
           mortl   MOR-TL du depot : on ajoute les derivees d^k u / dx_s^k, k = 1..ORDRE_MORTL, seuils EPS_MORTL.
       Le Gram-Schmidt du depot selectionne en norme R (raideur) ; la base est ensuite re-orthonormalisee pour le
       produit scalaire des erreurs (meme sous-espace).
    3. Deux modeles reduits : "region_SEM+reduit" (SEM dans la region des sources, u = Phi a dans le reste, couplage
       par les noeuds de l'interface) et "POD_seul" (u = Phi a partout).
    4. Erreur du modele reduit sur les autres sources (test), domaine entier, relative et cumulee sur les snapshots :
           err_reduit = sqrt( sum_k ||u(t_k) - u_reduit(t_k)||_w^2 / sum_k ||u(t_k)||_w^2 ),
       u : SEM complet ; u_reduit : solution du modele reduit (u_reduit = Phi a dans la partie reduite, ou a(t) vient de
       l'equation reduite, sans connaitre u). C'est l'erreur de toutes les figures, sauf energie_cumulee.png.
       ||v||_w^2 = sum_i w_i v_i^2, avec w = W, poids de quadrature GLL (norme L2 : sum_i W_i v_i^2 ~ integrale de v^2),
       ou w = M = W / c^2 (--produit-scalaire).
       Colonnes "projection" de resultats.csv : la meme formule avec Phi Phi^T diag(w) u a la place de u_reduit, sur les
       ddl reduits seulement. C'est le mieux possible avec cette base ; en POD_seul, err_reduit >= projection.

Les operateurs SEM, le Gram-Schmidt et le propagateur reduit viennent du depot (utilities2D). Le leapfrog du SEM complet
est reecrit ici (Leapfrog) : memes formules que AcousticSolver2D.execute, mais en float64, par lots de sources et sans
factorisation creuse, donc 5 a 10 fois plus rapide. C'est lui qui sert de reference pour les temps de calcul.

    python compressibilite_wave_equation.py
    python compressibilite_wave_equation.py --methode svd mortl --geometrie bande --modele gradient_vertical --no-gif

Resultats dans compressibilite_wave_equation_results/ : compressibilite.png (geometrie, erreur selon N),
energie_cumulee.png, erreur_position_source.png, erreur_temps.png, propagation_<methode>_lineaire.gif et _log.gif,
resultats.csv, execution.log, et temps.csv : temps hors ligne et en ligne de chaque methode avec le plus petit N dont
l'erreur est <= TOL_TEMPS. Tests : pytest test_compressibilite_wave_equation.py
"""
import argparse
import csv
import sys
import time
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import scipy.linalg as sla
from matplotlib.animation import FuncAnimation
from numpy.polynomial.hermite_e import hermeval
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from sem2d_depot import (FACES, VELOCITY_MODEL_TYPES, CartesianQuadMesh, SEM2DSolver, gram_schmidt_depot, ricker,
                         sand_block_extent, velocity_field)
from utilities2D.solvers.rom import reduced_row_operators

# ============================================================ parametres (la plupart ont aussi une option)
# --- physique
MODELE = "layers6_sand_block"  # ou constant, layers, gradient_vertical, gradient_horizontal, gaussian
C_BASE = 1500.0                # vitesse de reference (m/s)
F0 = 15.0                      # frequence centrale de l'ondelette de Ricker (Hz)
LONGUEURS = (600.0, 900.0)     # Lx, Ly (m) ; y = profondeur
# --- maillage et temps
ELEMENTS = (20, 30)            # nombre d'elements (carres) en x et en y
DEGRE = 4                      # degre polynomial par element
T_FINAL = 1.0                  # duree simulee (s)
SECURITE_CFL = 0.9             # dt <= SECURITE_CFL * dt_stable
N_SNAPSHOTS = 100              # instants retenus par simulation, uniformes dans ]0, T_FINAL]
# --- sources
N_SOURCES = 200                # nombre total de sources, equireparties en x
N_TRAIN = 20                   # sources d'entrainement, equireparties ; les autres servent de test
SOURCE_Y = 40.0                # profondeur des sources (m)
SOURCE_X_FRAC = (0.1, 0.9)     # etendue en x, en fraction de Lx (region "bloc" + modele sable : tout le sable)
LARGEUR_SOURCE = 10.0          # ecart-type des sources gaussiennes (m)
# --- region SEM : "bloc" (rectangle autour du bloc de sable) ou "bande" (horizontale, pleine largeur)
GEOMETRIE = "bloc"
MARGE_BLOC_LAMBDA = 0.5        # bloc : marge autour du sable, en longueurs d'onde
BLOC = None                    # bloc : ou bien (x0, x1, y1) explicite, en metres
SEPARATION_LAMBDA = 2.0        # bande : distance entre les sources et le bas de la bande, en longueurs d'onde
Y_SEPARATION = None            # bande : ou bien profondeur explicite du bas de la bande, en metres
# --- bases reduites
METHODES = ("svd", "qr", "rsvd", "mortl")
PRODUIT_SCALAIRE = "W"         # "W" (norme L2) ou "M" (masse W / c^2) : POD et erreurs
N_SVD = (1, 5, 10, 20, 40, 80, 150, 300, 500, 800, 1000)   # tailles de base, SVD et rSVD
RSVD_P, RSVD_Q, RSVD_SEED = 10, 2, 0   # rSVD : colonnes en plus de N, iterations de puissance, graine
EPS_QR = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)   # QR-MOR : une base par seuil
EPS_MORTL = (1e-1, 1e-2, 1e-3, 1e-4)   # MOR-TL : une base par seuil
EPS_MIN_DEPOT = 1e-6           # plus petit seuil verifie avec le Gram-Schmidt du depot
ORDRE_MORTL = 1                # MOR-TL : ordre L >= 1 du developpement de Taylor en x_s
TAILLE_BUFFER = 100            # Gram-Schmidt du depot : snapshots orthogonalises ensemble
# --- sorties
TOLERANCES = (1e-1, 1e-2, 1e-3, 1e-4)  # tableau "plus petit N"
N_DEMO = 500                   # erreur_position_source.png, erreur_temps.png et GIF : meme N pour toutes les methodes
ESSAIS_N = 15                  # ... QR-MOR et MOR-TL : nombre maximal de seuils essayes pour obtenir ce N
TEMPS = True                   # chronometrer le SEM complet et les modeles reduits
TOL_TEMPS = 1e-3               # ... avec la plus petite base dont le pire cas est <= TOL_TEMPS
PRECISION_N = 5                # ... trouvee par dichotomie, a PRECISION_N modes pres
REPETITIONS_TEMPS = 3          # ... meilleur temps sur plusieurs essais
GIF = True                     # deux GIF de propagation par methode : amplitude en echelle lineaire et log
GIF_FRAMES, GIF_FPS, GIF_DPI = 60, 12, 70
TAILLE_LOT = 45                # sources simulees ensemble
SORTIE = "compressibilite_wave_equation_results"

# Axe y de toutes les figures d'erreur du modele reduit (aussi erreur_cout.png de grassmann_wave_equation.py)
ERREUR_REDUIT = "erreur espace-temps relative du modele reduit, domaine entier"

NOMS = {"svd": "SVD", "qr": "QR-MOR", "rsvd": "rSVD", "mortl": "MOR-TL"}
STYLES = {"svd": dict(color="tab:blue", marker="o", lw=3.5), "rsvd": dict(color="tab:green", marker="^", lw=1.2),
          "qr": dict(color="tab:red", marker="s", lw=1.2), "mortl": dict(color="tab:purple", marker="D", lw=1.2)}


def parse_args(argv=None, sortie=SORTIE):
    """Options de la ligne de commande ; leurs valeurs par defaut sont les constantes ci-dessus. `sortie` : nom du
    dossier de resultats par defaut (grassmann_wave_equation.py donne le sien)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", choices=VELOCITY_MODEL_TYPES, default=MODELE)
    p.add_argument("--c-base", type=float, default=C_BASE)
    p.add_argument("--f0", type=float, default=F0)
    p.add_argument("--lengths", type=float, nargs=2, default=LONGUEURS, metavar=("LX", "LY"))
    p.add_argument("--elements", type=int, nargs=2, default=ELEMENTS, metavar=("NX", "NY"))
    p.add_argument("--degree", type=int, default=DEGRE)
    p.add_argument("--t-final", type=float, default=T_FINAL)
    p.add_argument("--n-snapshots", type=int, default=N_SNAPSHOTS)
    p.add_argument("--n-sources", type=int, default=N_SOURCES)
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--source-y", type=float, default=SOURCE_Y)
    p.add_argument("--source-width", type=float, default=LARGEUR_SOURCE)
    p.add_argument("--geometrie", choices=("bande", "bloc"), default=GEOMETRIE)
    p.add_argument("--bloc", type=float, nargs=3, default=BLOC, metavar=("X0", "X1", "Y1"))
    p.add_argument("--y-separation", type=float, default=Y_SEPARATION)
    p.add_argument("--methode", nargs="+", choices=METHODES, default=METHODES)
    p.add_argument("--produit-scalaire", choices=("W", "M"), default=PRODUIT_SCALAIRE)
    p.add_argument("--n-svd", type=int, nargs="+", default=N_SVD)
    p.add_argument("--eps-qr", type=float, nargs="+", default=EPS_QR)
    p.add_argument("--eps-mortl", type=float, nargs="+", default=EPS_MORTL)
    p.add_argument("--ordre-mortl", type=int, default=ORDRE_MORTL)
    p.add_argument("--n-demo", type=int, default=N_DEMO)
    p.add_argument("--temps", action=argparse.BooleanOptionalAction, default=TEMPS)
    p.add_argument("--gif", action=argparse.BooleanOptionalAction, default=GIF)
    p.add_argument("--taille-lot", type=int, default=TAILLE_LOT)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / sortie)
    a = p.parse_args(argv)
    if a.ordre_mortl < 1:
        p.error("--ordre-mortl >= 1 (l'ordre 0 est la methode qr)")
    if min(*a.eps_qr, *a.eps_mortl) < EPS_MIN_DEPOT:
        p.error(f"--eps-qr et --eps-mortl : seuils >= {EPS_MIN_DEPOT:g} (cf. EPS_MIN_DEPOT)")
    return a


# ============================================================ probleme
def build_region(a, mesh, speed):
    """Choisit la zone gardee en SEM autour des sources, et la ligne ou se trouvent les sources.

    Retourne (region, lam, x_lo, x_hi) : region = (x0, x1, y1), c.-a-d. le rectangle [x0, x1] x [0, y1] cale sur les
    aretes d'elements ; lam = c / f0, longueur d'onde de reference ; [x_lo, x_hi], etendue en x des sources. Arrete le
    programme si une source deborde de la region."""
    Lx, Ly = a.lengths
    (nex, ney), h = mesh.elements, mesh.h[0]
    x, y = mesh.coordinates.T
    x_lo, x_hi = SOURCE_X_FRAC[0] * Lx, SOURCE_X_FRAC[1] * Lx
    lam = speed.mean() / a.f0
    if a.geometrie == "bande":
        # Bande horizontale : sa profondeur depend de lam, et lam de la vitesse moyenne dans la bande
        def bottom(lam):
            """Profondeur voulue du bas de la bande."""
            return a.source_y + SEPARATION_LAMBDA * lam if a.y_separation is None else a.y_separation

        for _ in range(10):                                # point fixe : c moyen entre les sources et le trait
            lam = speed[(y >= a.source_y) & (y <= max(bottom(lam), a.source_y + h))].mean() / a.f0
        region = 0.0, Lx, h * np.clip(round(bottom(lam) / h), 1, ney - 1)
    else:
        # Rectangle : donne par --bloc, ou bloc de sable du modele + une marge
        sand = a.modele == "layers6_sand_block"
        left, right, side = sand_block_extent(Lx, Ly)
        if sand:                                           # vitesse du sable, ou sont les sources
            lam = speed[(x >= left) & (x <= right) & (y <= side)].mean() / a.f0
        if a.bloc is not None:
            x0, x1, y1 = a.bloc
        elif sand:
            margin = MARGE_BLOC_LAMBDA * lam
            x0, x1, y1 = left - margin, right + margin, side + margin
        else:
            raise SystemExit("geometrie 'bloc' sans bloc de sable (--modele) : donner --bloc X0 X1 Y1")
        # On agrandit le rectangle jusqu'aux aretes d'elements les plus proches
        region = (h * max(np.floor(x0 / h + 1e-9), 0), h * min(np.ceil(x1 / h - 1e-9), nex),
                  h * np.clip(np.ceil(y1 / h - 1e-9), 1, ney - 1))
        if sand:
            x_lo, x_hi = left + 3 * a.source_width, right - 3 * a.source_width
    # Les sources sont des gaussiennes : a 4 ecarts-types de leur centre elles sont negligeables
    d = 4 * a.source_width
    if a.source_y + d > region[2] or (a.geometrie == "bloc" and (x_lo - d < region[0] or x_hi + d > region[1])):
        raise SystemExit(f"Sources (x de {x_lo:g} a {x_hi:g} m, y = {a.source_y:g} m) pas entierement dans la region "
                         f"SEM [{region[0]:g}, {region[1]:g}] x [0, {region[2]:g}] m")
    return region, lam, x_lo, x_hi


def source_matrix(p, x_sources, order=0):
    """Second membre spatial g de l'equation pour chaque position x_s : tableau (ddl, source).

    order = 0 : la source gaussienne W exp(-|x - x_s|^2 / (2 sigma^2)). order = k >= 1 (MOR-TL) : sa derivee k-ieme par
    rapport a x_s, ou apparait le polynome d'Hermite He_k ; simuler avec cette source donne d^k u / dx_s^k."""
    x, y = p.mesh.coordinates[p.free].T
    xi, eta = (x[:, None] - x_sources) / p.sigma, (y[:, None] - p.source_y) / p.sigma
    return p.W[:, None] * hermeval(xi, [0] * order + [1]) / p.sigma ** order * np.exp(-(xi ** 2 + eta ** 2) / 2)


def build_problem(a):
    """Construit l'objet `p` qui contient tout le probleme et que les autres fonctions recoivent en argument.

    Tout est donne sur les ddl libres (surface y = 0 exclue) :
    R raideur, m et s diagonales de la masse et de l'amortissement (ABC), W poids GLL, w poids du produit scalaire ;
    dt, nsteps, ft = ricker(n dt), snap = pas des snapshots ; g sources (une colonne par x_sources), train, test ;
    configs = {nom: (ddl en SEM, ddl reduits)}."""
    # Maillage, vitesse et region SEM
    mesh = CartesianQuadMesh(tuple(a.elements), a.degree, tuple(a.lengths))
    speed_fn = partial(velocity_field, a.modele, c_value=a.c_base, Lx=a.lengths[0], Ly=a.lengths[1])
    speed = speed_fn(*mesh.coordinates.T)
    region, lam, x_lo, x_hi = build_region(a, mesh, speed)

    # Matrices assemblees par le depot, restreintes aux ddl libres
    solver = SEM2DSolver(mesh, speed_fn, abc_faces=FACES, dirichlet_faces=("y_min",))
    free = np.flatnonzero(~solver.dirichlet_mask)
    R, m, W = solver.stiffness[free][:, free].tocsr(), solver.mass[free], solver.ops.W[free]
    # Pas de temps : le plus grand pas stable (CFL) qui tombe juste sur t_final
    nsteps = int(np.ceil(a.t_final / solver.stable_dt(SECURITE_CFL)))
    dt = a.t_final / nsteps
    # Sources equireparties ; n_train d'entre elles servent a l'entrainement
    x_sources = np.linspace(x_lo, x_hi, a.n_sources)
    train = np.unique(np.round(np.linspace(0, a.n_sources - 1, a.n_train)).astype(int))
    # Partage des ddl : idx_F dans la region SEM (interface comprise), idx_R dans le reste
    x, y = mesh.coordinates[free].T
    in_region = (x >= region[0] - 1e-6) & (x <= region[1] + 1e-6) & (y <= region[2] + 1e-6)
    idx_F, idx_R = np.flatnonzero(in_region), np.flatnonzero(~in_region)

    p = SimpleNamespace(
        mesh=mesh, speed=speed, solver=solver, free=free, R=R, m=m, s=solver.damping[free], W=W,
        w=W if a.produit_scalaire == "W" else m, dt=dt, nsteps=nsteps,
        ft=np.array([ricker(n * dt, a.f0) for n in range(nsteps + 1)]),
        snap=np.unique(np.round(np.linspace(0, nsteps, a.n_snapshots + 1)[1:]).astype(int)),
        sigma=a.source_width, source_y=a.source_y, x_sources=x_sources, train=train,
        test=np.setdiff1d(np.arange(a.n_sources), train), region=region, lam=lam, idx_F=idx_F, idx_R=idx_R,
        configs={"region_SEM+reduit": (idx_F, idx_R), "POD_seul": (np.array([], dtype=int), np.arange(free.size))})
    p.g = source_matrix(p, x_sources)

    # Resume affiche, avec un controle de la finesse du maillage
    nodes = speed.min() / (2.5 * a.f0) / (mesh.h[0] / a.degree)
    print(f"Maillage : {mesh.shape[0]} x {mesh.shape[1]} noeuds, degre {a.degree}, {nodes:.1f} noeuds par longueur "
          f"d'onde minimale (f_max = 2.5 f0)" + ("  ATTENTION : maillage trop grossier" if nodes < 2 else ""))
    print(f"Temps : {nsteps} pas de {dt:.3e} s, {p.snap.size} snapshots par source")
    print(f"Region SEM ({a.geometrie}) : [{region[0]:g}, {region[1]:g}] x [0, {region[2]:g}] m, {idx_F.size} ddl ; "
          f"reste : {idx_R.size} ddl ; lambda_0 = {lam:.0f} m")
    print(f"Sources : {train.size} d'entrainement et {p.test.size} de test, x de {x_lo:g} a {x_hi:g} m")
    return p


# ============================================================ schemas en temps (leapfrog)
@numba.njit(cache=True)
def leapfrog_batch(indptr, indices, data, u, prev, m2, minus, plus, dt2, f, g, out):
    """Un pas de temps du SEM pour un lot de sources (une par colonne), ecrit dans `out` :
        out = (m2 u - dt2 R u - minus prev + dt2 f g) / plus
    Meme produit par R (CSR) que csr_matvec du depot, mais R n'est lue qu'une fois pour tout le lot."""
    n, B = u.shape
    Ru = np.empty(B)
    for i in range(n):
        Ru[:] = 0.0
        # ligne i du produit R u, pour toutes les sources
        for jj in range(indptr[i], indptr[i + 1]):
            v, j = data[jj], indices[jj]
            for b in range(B):
                Ru[b] += v * u[j, b]
        for b in range(B):
            out[i, b] = (m2[i] * u[i, b] - dt2 * Ru[b] - minus[i] * prev[i, b] + dt2 * f * g[i, b]) / plus[i]


@numba.njit(cache=True)
def leapfrog_single(u, prev, Ru, m2, minus, plus, dt2, f, g, out):
    """Un pas de temps du SEM pour une seule source : meme formule que leapfrog_batch, Ru deja calcule (le produit creux
    de scipy est alors plus rapide)."""
    for i in range(u.shape[0]):
        out[i] = (m2[i] * u[i] - dt2 * Ru[i] - minus[i] * prev[i] + dt2 * f * g[i]) / plus[i]


class Leapfrog:
    """Simulation SEM pas a pas, pour les sources g (une par colonne), sur tous les ddl ou seulement sur `idx` :
        (M + dt/2 S) u^{n+1} = 2 M u^n - dt^2 R u^n - (M - dt/2 S) u^{n-1} + dt^2 f_n g
    M et S sont diagonales : chaque pas est explicite, sans systeme a resoudre. Depart au repos.
    `u` est le champ courant ; c'est un tampon reutilise : le copier pour le garder."""

    def __init__(self, p, g, idx=None):
        """Prepare les coefficients du schema et les trois champs u^{n-1} (prev), u^n (u) et u^{n+1} (next)."""
        R, m, s = p.R, p.m, p.s
        if idx is not None:
            R, m, s, g = R[idx][:, idx], m[idx], s[idx], g[idx]
        self.R, self.ft, self.dt2 = R, p.ft, p.dt ** 2
        self.m2, self.minus, self.plus = 2 * m, m - 0.5 * p.dt * s, m + 0.5 * p.dt * s
        self.g = np.ascontiguousarray(g)
        self.u = np.zeros_like(self.g)
        # u^{-1} tel que le champ et sa vitesse soient nuls a t = 0 (ordre 2)
        self.prev = 0.5 * self.dt2 * p.ft[0] * self.g / m[:, None]
        self.next = np.empty_like(self.g)

    def advance(self, n):
        """Passe de u^n a u^{n+1}, puis echange les trois tampons."""
        diag = self.m2, self.minus, self.plus, self.dt2, self.ft[n]
        if self.g.shape[1] == 1:
            leapfrog_single(self.u[:, 0], self.prev[:, 0], self.R @ self.u[:, 0], *diag, self.g[:, 0], self.next[:, 0])
        else:
            leapfrog_batch(self.R.indptr, self.R.indices, self.R.data, self.u, self.prev, *diag, self.g, self.next)
        self.prev, self.u, self.next = self.u, self.next, self.prev


class Hybrid:
    """Modele reduit pas a pas : SEM sur les ddl iF, u = Psi a sur les ddl iR (N inconnues a au lieu de iR.size), les
    deux parties echangeant leurs valeurs a l'interface. Meme schema en temps que Leapfrog. iF vide : POD seul.
        M_F u'' + S_F u' + R_FF u + G a                        = f g_F           G = R_FR Psi
        (Psi^T M_R Psi) a'' + (Psi^T S_R Psi) a' + a + G^T u_F = f Psi^T g_R
    Psi engendre le meme espace que Phi mais verifie Psi^T R_RR Psi = I, comme les bases du depot : on peut utiliser son
    propagateur reduit, a^{n+1} = A [a^n ; a^{n-1}] + f_n B - C u_F^n. G n'a que les lignes de l'interface."""

    def __init__(self, p, iF, iR, Phi, g):
        """Projette les operateurs sur la base Phi (une fois pour toutes, avant la boucle en temps)."""
        self.iF, self.iR, self.ft, self.N = iF, iR, p.ft, Phi.shape[1]
        # Changement de base Phi -> Psi, pour que la raideur reduite soit l'identite
        L = np.linalg.cholesky(Phi.T @ (p.R[iR][:, iR] @ Phi))
        self.Psi = Psi = np.ascontiguousarray(sla.solve_triangular(L, Phi.T, lower=True).T)
        # Masse, amortissement et sources reduits
        Mr, Sr, gr = Psi.T @ (p.m[iR, None] * Psi), Psi.T @ (p.s[iR, None] * Psi), Psi.T @ g[iR]
        # Couplage : seules les lignes non nulles de R_FR (noeuds de l'interface) comptent
        R_FR = p.R[iF][:, iR]
        self.interface = np.flatnonzero(np.diff(R_FR.indptr))
        self.G = np.asarray(R_FR[self.interface] @ Psi)
        # Propagateur du depot ; le couplage est passe comme des sources supplementaires, puis separe
        self.A, BC = reduced_row_operators(Mr, Sr, np.vstack([gr.T, self.G]), p.dt, 0, self.N)
        self.B, self.C = np.ascontiguousarray(BC[:, :g.shape[1]]), np.ascontiguousarray(BC[:, g.shape[1]:])
        # Etat initial au repos, comme dans Leapfrog
        self.x = np.zeros((2 * self.N, g.shape[1]))        # [a^n ; a^{n-1}]
        self.x[self.N:] = 0.5 * p.dt ** 2 * p.ft[0] * np.linalg.solve(Mr, gr)
        # Partie SEM, et facteur dt^2 / (M + dt/2 S) du terme de couplage a l'interface
        self.sem = Leapfrog(p, g, iF)
        self.to_interface = p.dt ** 2 / self.sem.plus[self.interface, None]

    def advance(self, n):
        """Passe de (u_F^n, a^n) a (u_F^{n+1}, a^{n+1})."""
        a = self.x[:self.N]
        new = self.A @ self.x + self.ft[n] * self.B
        if self.interface.size:
            # chaque partie recoit l'effet de l'autre, pris au temps n
            new -= self.C @ self.sem.u[self.interface]
            self.sem.advance(n)
            self.sem.u[self.interface] -= self.to_interface * (self.G @ a)
        self.x[self.N:] = a
        self.x[:self.N] = new

    def field(self):
        """Champ complet (ddl, source) : SEM dans la region, Psi a dans le reste."""
        u = np.empty((self.iF.size + self.iR.size, self.x.shape[1]))
        u[self.iF] = self.sem.u
        u[self.iR] = self.Psi @ self.x[:self.N]
        return u


def simulate_snapshots(p, g, steps=None):
    """Lance le SEM complet pour les sources g et garde le champ aux pas `steps` (defaut : p.snap).
    Retourne un tableau (ddl, source, instant)."""
    steps = p.snap if steps is None else steps
    sem, out = Leapfrog(p, g), []
    for n in range(steps[-1]):
        sem.advance(n)
        if n + 1 in steps:
            out.append(sem.u.copy())
    return np.stack(out, axis=2)


# ============================================================ bases reduites
def pod_svd(S, w):
    """Base POD des snapshots S (un par colonne). Retourne (Phi, sigma) : modes ranges du plus au moins energetique,
    avec Phi^T diag(w) Phi = I, et valeurs singulieres. Les N premiers modes sont la meilleure base de taille N pour S.
    On se ramene au produit scalaire euclidien en multipliant par sqrt(w), puis on revient."""
    sq = np.sqrt(w)[:, None]
    u, sigma, _ = np.linalg.svd(sq * S, full_matrices=False)
    return u / sq, sigma


def pod_rsvd(S, w, n, oversampling=RSVD_P, power_iter=RSVD_Q, seed=RSVD_SEED):
    """Comme pod_svd, mais calcule seulement une approximation des n premiers modes, par SVD randomisee (Halko,
    Martinsson & Tropp 2011) : S est projetee sur n + oversampling directions aleatoires avant la SVD. La normalisation
    "QR" est imposee : celle par defaut de scikit-learn perd de la precision sur les derniers modes quand power_iter <=
    2."""
    sq = np.sqrt(w)[:, None]
    u, sigma, _ = randomized_svd(sq * S, n, n_oversamples=min(oversampling, min(S.shape) - n), n_iter=power_iter,
                                 power_iteration_normalizer="QR", transpose=False, random_state=seed)
    return u / sq, sigma


def depot_basis(p, candidates, iR, eps):
    """Base QR-MOR ou MOR-TL : Gram-Schmidt tronque du depot sur les ddl iR. Un candidat est ajoute a la base si la part
    que la base ne represente pas encore depasse le seuil eps (en norme R, au carre). candidates : liste par ordre de
    Taylor de tableaux (ddl, n) ; ils sont prolonges par 0 hors de iR, leur norme R est donc celle du reste."""
    rows, full = p.free[iR], []
    for S in candidates:
        full.append(np.zeros((p.mesh.ndof, S.shape[1])))
        full[-1][rows] = S[iR]
    Phi = gram_schmidt_depot(p.solver, full, eps, TAILLE_BUFFER)[rows]
    # Meme espace, mais base orthonormee pour le produit scalaire w, comme la POD
    L = np.linalg.cholesky(Phi.T @ (p.w[iR, None] * Phi))
    return np.ascontiguousarray(sla.solve_triangular(L, Phi.T, lower=True).T)


def build_family(p, a, method, iR, candidates):
    """Construit toutes les bases d'une methode sur les ddl iR : une par taille N (svd, rsvd) ou par seuil eps (qr,
    mortl). Retourne une liste de (eps, Phi), eps = None pour svd et rsvd. candidates[0] : snapshots de u ; les suivants
    (MOR-TL) : snapshots des derivees d^k u / dx_s^k."""
    S, w = candidates[0][iR], p.w[iR]
    sizes = [n for n in a.n_svd if n <= min(S.shape)]
    if method == "svd":
        Phi = pod_svd(S, w)[0]
        return [(None, np.ascontiguousarray(Phi[:, :n])) for n in sizes]
    if method == "rsvd":
        return [(None, np.ascontiguousarray(pod_rsvd(S, w, n)[0])) for n in sizes]
    if method == "qr":
        return [(eps, depot_basis(p, candidates[:1], iR, eps)) for eps in a.eps_qr]
    return [(eps, depot_basis(p, candidates, iR, eps)) for eps in a.eps_mortl]


def training_snapshots(p, a):
    """Simule les sources d'entrainement. Retourne (candidates, {methode: temps de ses simulations}) ; candidates[k] :
    snapshots (ddl, source x instant) de u (k = 0) et, pour MOR-TL, de d^k u / dx_s^k (k = 1..ordre_mortl)."""
    candidates, times = [], []
    for k in range(a.ordre_mortl + 1 if "mortl" in a.methode else 1):
        t0 = time.perf_counter()
        candidates.append(simulate_snapshots(p, source_matrix(p, p.x_sources[p.train], k)).reshape(p.free.size, -1))
        times.append(time.perf_counter() - t0)
    return candidates, {method: sum(times) if method == "mortl" else times[0] for method in a.methode}


def build_bases(p, a, candidates):
    """Construit les bases de toutes les methodes et configurations a partir de training_snapshots.

    Retourne deux objets : liste de dict(config, methode, eps, N, Phi, erreur_entrainement), et {config: valeurs
    singulieres des snapshots}."""
    bases, sigma = [], {}
    for config, (_, iR) in p.configs.items():
        # Valeurs singulieres exactes : erreur optimale, pour energie_cumulee.png
        S, w = candidates[0][iR], p.w[iR, None]
        sigma[config] = np.linalg.svd(np.sqrt(w) * S, compute_uv=False)
        for method in a.methode:
            family = build_family(p, a, method, iR, candidates)
            print(f"  {config}, {NOMS[method]} : {len(family)} bases")
            for eps, Phi in family:
                # part des snapshots d'entrainement que la base ne represente pas
                err2 = np.sum(w * (S - Phi @ (Phi.T @ (w * S))) ** 2) / np.sum(w * S ** 2)
                bases.append(dict(config=config, methode=method, eps=eps, N=Phi.shape[1], Phi=Phi,
                                  erreur_entrainement=np.sqrt(err2)))
    return bases, sigma


def build_single(p, method, iR, candidates, size):
    """Construit une seule base : size = N (svd, rsvd) ou eps (qr, mortl)."""
    return build_family(p, SimpleNamespace(n_svd=[size], eps_qr=[size], eps_mortl=[size]), method, iR, candidates)[0][1]


def basis_of_size(p, method, iR, candidates, N):
    """Construit une base de N vecteurs. Retourne (eps, Phi), eps = None pour svd et rsvd.

    qr, mortl : N depend du seuil eps. On encadre eps entre un seuil qui donne trop peu de vecteurs et un qui en donne
    trop, en coupant l'intervalle par interpolation ou, une fois sur deux, au milieu (en log). La taille varie par
    sauts : si aucun seuil essaye ne donne exactement N, on garde la base de taille la plus proche."""
    if method in ("svd", "rsvd"):
        return None, build_single(p, method, iR, candidates, N)
    ends = {}                                              # {trop de vecteurs (bool) : (log eps, taille)}
    best = None
    for trial, eps in enumerate((1.0, EPS_MIN_DEPOT, *[None] * ESSAIS_N)):
        if eps is None:
            if len(ends) < 2:                              # N hors d'atteinte
                break
            (x0, n0), (x1, n1) = ends[False], ends[True]
            if x0 - x1 < 1e-3:                             # la taille saute par-dessus N
                break
            share = (N - n0) / (n1 - n0) if trial % 2 == 0 else 0.5
            eps = float(np.exp(x0 + (x1 - x0) * share))
        Phi = build_single(p, method, iR, candidates, eps)
        size = Phi.shape[1]
        if best is None or abs(size - N) < abs(best[1].shape[1] - N):
            best = eps, Phi
        if size == N:
            break
        ends[size > N] = np.log(eps), size
    return best


def same_size_bases(p, a, candidates):
    """Une base de a.n_demo vecteurs par configuration et par methode : liste de dict(config, methode, eps, N, Phi)."""
    bases = []
    for config, (_, iR) in p.configs.items():
        for method in a.methode:
            eps, Phi = basis_of_size(p, method, iR, candidates, min(a.n_demo, *candidates[0][iR].shape))
            bases.append(dict(config=config, methode=method, eps=eps, N=Phi.shape[1], Phi=Phi))
    return bases


# ============================================================ erreurs sur les sources de test
def evaluate(p, bases, batch, sources=None):
    """Teste toutes les bases sur les sources de test : compare chaque modele reduit au SEM complet. sources : numeros
    des sources a utiliser a la place de p.test (sans affichage).

    Ajoute a chaque base "erreur" (modele reduit, domaine entier) et "projection" (meilleure approximation possible dans
    la base, ddl reduits), une valeur par source de test. Le SEM complet et tous les modeles reduits avancent ensemble,
    par lots de sources : aucune trajectoire n'est stockee."""
    test = p.test if sources is None else sources
    for basis in bases:
        basis["erreur"], basis["projection"] = np.zeros(test.size), np.zeros(test.size)
    t0 = time.perf_counter()
    for start in range(0, test.size, batch):
        lot = slice(start, start + batch)
        g = p.g[:, test[lot]]
        exact = Leapfrog(p, g)
        models = [Hybrid(p, *p.configs[basis["config"]], basis["Phi"], g) for basis in bases]
        norm2 = {config: 0.0 for config in p.configs}      # ||u_SEM||^2 sur les ddl reduits de chaque configuration
        for n in range(p.nsteps):
            # Tous les modeles avancent du meme pas ; aux snapshots, on cumule les ecarts au carre
            exact.advance(n)
            for model in models:
                model.advance(n)
            if n + 1 in p.snap:
                for config, (_, iR) in p.configs.items():
                    norm2[config] = norm2[config] + p.w[iR] @ exact.u[iR] ** 2
                for basis, model in zip(bases, models):
                    uR, wR, Phi = exact.u[model.iR], p.w[model.iR], basis["Phi"]
                    basis["erreur"][lot] += p.w @ (model.field() - exact.u) ** 2
                    basis["projection"][lot] += wR @ (uR - Phi @ (Phi.T @ (wR[:, None] * uR))) ** 2
        # Fin du lot : des ecarts cumules aux erreurs relatives
        for basis in bases:
            basis["erreur"][lot] = np.sqrt(basis["erreur"][lot] / norm2["POD_seul"])          # domaine entier
            basis["projection"][lot] = np.sqrt(basis["projection"][lot] / norm2[basis["config"]])
        if sources is None:
            print(f"  {min(start + batch, test.size)}/{test.size} sources de test, {time.perf_counter() - t0:.0f} s")


def family_of(bases, config, method):
    """Bases d'une configuration et d'une methode donnees."""
    return [b for b in bases if b["config"] == config and b["methode"] == method]


def pick_basis(family, tol):
    """Plus petite base dont le pire cas est <= tol, sinon la plus precise."""
    good = [b for b in family if b["erreur"].max() <= tol]
    return min(good, key=lambda b: b["N"]) if good else min(family, key=lambda b: b["erreur"].max())


def smallest_basis(p, family, iR, candidates, tol, batch):
    """Plus petite base d'une methode dont le pire cas est <= tol, a PRECISION_N modes pres : dichotomie sur N (svd,
    rsvd) ou sur eps (qr, mortl), entre deux bases deja testees de `family`. Si aucune ne convient : la plus precise.

    Les essais ne portent que sur les pires sources connues ; la base retenue est ensuite testee sur toutes les sources,
    et la recherche reprend si elle echoue."""
    family = sorted(family, key=lambda b: b["N"])
    first = next((i for i, b in enumerate(family) if b["erreur"].max() <= tol), 0)
    if first == 0:                                             # aucune ne convient, ou la plus petite convient deja
        return pick_basis(family, tol)
    method, (low, high) = family[0]["methode"], family[first - 1:first + 1]   # N trop petit, N suffisant
    checked, sources = high, {worst_source(p, low), worst_source(p, high)}    # checked : testee sur toutes les sources
    while True:
        while high["N"] - low["N"] > PRECISION_N:
            N, eps = (low["N"] + high["N"]) // 2, None
            if method == "svd":
                Phi = np.ascontiguousarray(high["Phi"][:, :N])     # bases emboitees : pas de nouvelle SVD
            elif method == "rsvd":
                Phi = build_single(p, method, iR, candidates, N)
            else:
                eps = np.sqrt(low["eps"] * high["eps"])
                Phi = build_single(p, method, iR, candidates, eps)
            if not low["N"] < Phi.shape[1] < high["N"]:
                break
            middle = dict(config=high["config"], methode=method, eps=eps, N=Phi.shape[1], Phi=Phi)
            evaluate(p, [middle], batch, np.array(sorted(sources)))
            low, high = (low, middle) if middle["erreur"].max() <= tol else (middle, high)
        if high is checked:
            return high
        evaluate(p, [high], batch, p.test)
        if high["erreur"].max() <= tol:
            return high
        sources.add(worst_source(p, high))
        low, high = high, checked


def worst_source(p, basis):
    """Numero de la source de test ou cette base donne la plus grande erreur."""
    return p.test[np.argmax(basis["erreur"])]


def label(basis):
    """Nom d'une base pour les legendes, par exemple "QR-MOR, eps = 1e-03, N = 454"."""
    eps = "" if basis["eps"] is None else f", eps = {basis['eps']:.0e}"
    return f"{NOMS[basis['methode']]}{eps}, N = {basis['N']}"


def simulate_worst_source(p, basis, frame_steps):
    """Rejoue la pire source de test d'une base en gardant l'erreur a tous les pas de temps, pour erreur_temps.png et le
    GIF. Retourne un objet avec t, err2 = ||u_reduit - u_SEM||^2, ref2 = ||u_SEM||^2 ; frames : champs (exact, reduit)
    aux pas frame_steps."""
    source = worst_source(p, basis)
    g = p.g[:, [source]]
    exact, model = Leapfrog(p, g), Hybrid(p, *p.configs[basis["config"]], basis["Phi"], g)
    err2, ref2, frames = np.empty(p.nsteps), np.empty(p.nsteps), []
    for n in range(p.nsteps):
        exact.advance(n)
        model.advance(n)
        u, v = exact.u[:, 0], model.field()[:, 0]
        err2[n], ref2[n] = p.w @ (v - u) ** 2, p.w @ u ** 2
        if n + 1 in frame_steps:
            frames.append((u.copy(), v))
    return SimpleNamespace(label=f"{label(basis)}, x_s = {p.x_sources[source]:.0f} m", x_s=p.x_sources[source],
                           t=p.dt * np.arange(1, p.nsteps + 1), err2=err2, ref2=ref2, frames=frames,
                           frame_steps=frame_steps)


def measure_times(p, basis, repeats):
    """Chronometre une source : (SEM complet, assemblage du modele reduit, modele reduit) en secondes, meilleur
    essai."""
    g, times = p.g[:, [worst_source(p, basis)]], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        exact = Leapfrog(p, g)
        for n in range(p.nsteps):
            exact.advance(n)
        t1 = time.perf_counter()
        model = Hybrid(p, *p.configs[basis["config"]], basis["Phi"], g)
        t2 = time.perf_counter()
        for n in range(p.nsteps):
            model.advance(n)
        times.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
    return np.min(times, axis=0)


# ============================================================ tableaux
def residual_energy(sigma):
    """Part de l'energie des snapshots perdue en ne gardant que k modes POD :
    1 - E(k) = sum_{i>k} sigma_i^2 / sum_i sigma_i^2, k = 1..n : erreur de projection^2 des snapshots sur k modes."""
    tail = np.cumsum(sigma[::-1] ** 2)[::-1]
    return np.append(tail[1:], 0.0) / tail[0]


def print_errors(bases, configs, methods):
    """Affiche, par configuration, les erreurs de chaque base puis le plus petit N atteignant chaque tolerance."""
    for config in configs:
        print(f"\n=== {config} : erreur relative sur les sources de test ===")
        print(f"{'methode':>8s} {'eps':>7s} {'N':>5s} {'pire cas':>10s} {'moyenne':>10s} {'projection':>11s} "
              f"{'entrainement':>13s}")
        for method in methods:
            for b in family_of(bases, config, method):
                eps = "" if b["eps"] is None else f"{b['eps']:.0e}"
                print(f"{NOMS[method]:>8s} {eps:>7s} {b['N']:5d} {b['erreur'].max():10.2e} {b['erreur'].mean():10.2e} "
                      f"{b['projection'].max():11.2e} {b['erreur_entrainement']:13.2e}")
        print("Plus petit N dont le pire cas est <= " + ", ".join(f"{tol:g}" for tol in TOLERANCES) + " :")
        for method in methods:
            picks = [pick_basis(family_of(bases, config, method), tol) for tol in TOLERANCES]
            print(f"{NOMS[method]:>8s} : " + ", ".join(str(b["N"]) if b["erreur"].max() <= tol else "-"
                                                       for b, tol in zip(picks, TOLERANCES)))


def print_same_size(bases, N):
    """Affiche l'erreur des bases de meme taille, celles de erreur_position_source.png et erreur_temps.png."""
    print(f"\n=== Meme taille de base, N = {N} : erreur relative sur les sources de test ===")
    print(f"{'configuration':>18s} {'methode':>8s} {'eps':>8s} {'N':>5s} {'pire cas':>10s} {'moyenne':>10s}")
    for b in bases:
        eps = "" if b["eps"] is None else f"{b['eps']:.1e}"
        print(f"{b['config']:>18s} {NOMS[b['methode']]:>8s} {eps:>8s} {b['N']:5d} {b['erreur'].max():10.2e} "
              f"{b['erreur'].mean():10.2e}")


def results_rows(p, bases):
    """Lignes de resultats.csv : une par base."""
    return [dict(configuration=b["config"], methode=NOMS[b["methode"]], N=b["N"], eps=b["eps"],
                 erreur_pire_cas=b["erreur"].max(), erreur_moyenne=b["erreur"].mean(),
                 projection_pire_cas=b["projection"].max(), projection_moyenne=b["projection"].mean(),
                 erreur_entrainement=b["erreur_entrainement"], x_s_pire_source_m=p.x_sources[worst_source(p, b)])
            for b in bases]


def timing_rows(p, a, bases, candidates, t_simulations):
    """Lignes de temps.csv : cout de chaque methode avec sa plus petite base dont le pire cas est <= TOL_TEMPS.
    Hors ligne (une fois) : simulations d'entrainement + construction de cette seule base + precalculs (operateurs
    reduits, projection de la source). En ligne (par source) : pas de temps du modele reduit. Un seul thread."""
    rows = []
    for config, (_, iR) in p.configs.items():
        for method in a.methode:
            b = smallest_basis(p, family_of(bases, config, method), iR, candidates, TOL_TEMPS, a.taille_lot)
            with threadpool_limits(1):
                t0 = time.perf_counter()
                build_single(p, method, iR, candidates, b["N"] if b["eps"] is None else b["eps"])
                t_base = time.perf_counter() - t0
                full, assembly, reduced = measure_times(p, b, REPETITIONS_TEMPS)
            offline, error = t_simulations[method] + t_base + assembly, b["erreur"].max()
            rows.append(dict(
                configuration=config, methode=NOMS[method], N=b["N"], eps=b["eps"], erreur_pire_cas=error,
                tolerance_atteinte="oui" if error <= TOL_TEMPS else "non", simulations_s=t_simulations[method],
                construction_base_s=t_base, precalculs_s=assembly, hors_ligne_s=offline, en_ligne_ms=1e3 * reduced,
                sem_complet_ms=1e3 * full, acceleration=full / reduced))
            print(f"  {config}, {NOMS[method]} : N = {b['N']}")
    return rows


def print_timing(rows):
    """Affiche le tableau des temps de calcul (lignes de timing_rows)."""
    print(f"\n=== Temps, plus petit N dont le pire cas est <= {TOL_TEMPS:g} (* : non atteint) ; SEM complet "
          f"{np.median([r['sem_complet_ms'] for r in rows]):.1f} ms par source ===")
    print(f"{'configuration':>18s} {'methode':>8s} {'N':>5s} {'erreur':>9s}  {'simulations':>11s} {'base':>8s} "
          f"{'precalculs':>10s} {'hors ligne':>10s} {'en ligne':>9s} {'gain':>7s}")
    for r in rows:
        print(f"{r['configuration']:>18s} {r['methode']:>8s} {r['N']:5d} {r['erreur_pire_cas']:9.2e}"
              f"{' ' if r['tolerance_atteinte'] == 'oui' else '*'} {r['simulations_s']:9.2f} s "
              f"{r['construction_base_s']:6.2f} s {r['precalculs_s']:8.2f} s {r['hors_ligne_s']:8.2f} s "
              f"{r['en_ligne_ms']:6.1f} ms {r['acceleration']:5.2f} x")


def write_csv(path, rows, fmt=".6e"):
    """Ecrit une liste de dictionnaires dans un CSV ; les cles du premier donnent les colonnes, fmt le format des
    reels."""
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows({k: format(v, fmt) if isinstance(v, float) else v for k, v in row.items()} for row in rows)


# ============================================================ figures
def save_figure(fig, axes, path):
    """Ajoute grille et legende a chaque panneau, enregistre la figure et la ferme."""
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_region(ax, region, **style):
    """Trace le contour de la region SEM (le haut est la surface)."""
    x0, x1, y1 = region
    ax.plot([x0, x0, x1, x1], [0, y1, y1, 0], **style)


def plot_errors(path, p, bases, methods):
    """compressibilite.png : geometrie du probleme, et pire erreur selon la taille de la base."""
    fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(15, 6))
    (Lx, Ly), (nx, ny) = p.mesh.lengths, p.mesh.shape
    im = ax.imshow(p.speed.reshape(ny, nx), extent=(0, Lx, Ly, 0), aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="c (m/s)")
    draw_region(ax, p.region, color="white", lw=2, label="region SEM")
    for name, idx, style in (("test", p.test, dict(s=6, c="lightgray")),
                             ("entrainement", p.train, dict(s=28, c="red", marker="v"))):
        ax.scatter(p.x_sources[idx], np.full(idx.size, p.source_y), label=f"{name} ({idx.size})", **style)
    ax.set(xlabel="x (m)", ylabel="profondeur y (m)", title="Vitesse, region SEM et sources")
    for config, ls in zip(p.configs, ("-", "--")):
        for method in methods:
            family = family_of(bases, config, method)
            ax_err.semilogy([b["N"] for b in family], [b["erreur"].max() for b in family], ls=ls, ms=5,
                            **STYLES[method], label=f"{NOMS[method]}, {config}")
    ax_err.set(xlabel="taille de la base N", ylabel=ERREUR_REDUIT, title="Pire source de test")
    save_figure(fig, (ax, ax_err), path)


def draw_tolerances(ax):
    """Pointilles : energie negligee tol^2, soit une erreur de projection tol, pour chaque tolerance."""
    for tol in TOLERANCES:
        ax.axhline(tol ** 2, color="k", ls=":", lw=1)
        ax.annotate(f"erreur {tol:g}", (1, tol ** 2), xytext=(2, 3), textcoords="offset points", fontsize=8)


def mark_tolerances(ax, residual, color, **text):
    """Etoiles : plus petit N dont l'energie negligee residual[N - 1] est <= tol^2. text : position du texte."""
    for tol in TOLERANCES:
        n = np.argmax(residual <= tol ** 2) + 1
        ax.plot(n, residual[n - 1], "*", color=color, ms=9, zorder=3)
        ax.annotate(str(n), (n, residual[n - 1]), textcoords="offset points", fontsize=8, color=color,
                    **{"xytext": (5, 4), **text})


def plot_energy(path, bases, sigma, methods):
    """energie_cumulee.png : energie negligee 1 - E(N) de la POD, et erreur d'entrainement^2 des autres methodes (jamais
    sous la POD). Etoiles : plus petit N de la POD pour chaque tolerance."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, (config, s) in zip(axes, sigma.items()):
        residual = residual_energy(s)
        draw_tolerances(ax)
        ax.loglog(np.arange(1, s.size + 1), residual, color=STYLES["svd"]["color"], label="SVD (optimal)")
        for method in methods:
            if method != "svd":
                family = family_of(bases, config, method)
                ls = "none" if method == "rsvd" else "-"           # rSVD : confondue avec la courbe SVD
                ax.loglog([b["N"] for b in family], [b["erreur_entrainement"] ** 2 for b in family], ls=ls, ms=5,
                          label=NOMS[method], **STYLES[method])
        mark_tolerances(ax, residual, "k", xytext=(-6, -10), ha="right")
        ax.set(xlabel="N", title=config, ylim=(1e-15, 2))
    axes[0].set_ylabel("energie negligee 1 - E(N), snapshots d'entrainement")
    save_figure(fig, axes, path)


def plot_error_vs_position(path, p, bases, methods):
    """erreur_position_source.png : meme erreur que compressibilite.png, mais pour chaque source de test selon x_s, un
    panneau par configuration. Toutes les bases ont la meme taille (same_size_bases)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, config in zip(axes, p.configs):
        for x in p.x_sources[p.train]:
            ax.axvline(x, color="0.85", lw=0.8, zorder=0)
        for method in methods:
            b, = family_of(bases, config, method)
            ax.semilogy(p.x_sources[p.test], b["erreur"], **{**STYLES[method], "marker": None}, label=label(b))
        ax.set(xlabel="x_s (m) ; traits gris : sources d'entrainement", title=config)
    axes[0].set_ylabel(ERREUR_REDUIT)
    save_figure(fig, axes, path)


def plot_error_vs_time(path, demos):
    """erreur_temps.png, pire source de chaque methode, bases de meme taille : erreur cumulee de 0 a t, une fois l'onde
    partie. En t = T_FINAL, c'est l'erreur des autres figures (ici sur tous les pas de temps au lieu des seuls
    snapshots)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for method, d in demos.items():
        err2, ref2 = np.cumsum(d.err2), np.cumsum(d.ref2)
        ok = ref2 > 1e-8 * ref2.max()
        ax.semilogy(d.t[ok], np.sqrt(err2[ok] / ref2[ok]), **{**STYLES[method], "marker": None}, label=d.label)
    ax.set(xlabel="t (s)", ylabel=ERREUR_REDUIT,
           title="Pire source de test, region_SEM+reduit, erreur cumulee de 0 a t")
    save_figure(fig, [ax], path)


def make_gif(path, p, demo, log):
    """Film de la propagation pour la pire source : SEM complet | SEM + modele reduit | erreur (toujours en log10).
    Les deux champs sont en log10 si `log` (montre les petites amplitudes), sinon en echelle lineaire."""
    nx, ny = p.mesh.shape
    amplitude = max(np.abs(u).max() for u, _ in demo.frames)
    cumulated = np.sqrt(np.cumsum(demo.err2) / np.cumsum(demo.ref2))

    def image(u, log):
        """Champ normalise remis sur la grille complete du maillage, eventuellement en log10."""
        full = np.zeros(p.mesh.ndof)
        full[p.free] = u / amplitude
        return (np.log10(np.abs(full) + 1e-12) if log else full).reshape(ny, nx)

    def images(i):
        """Les trois panneaux de l'image i."""
        u, v = demo.frames[i]
        return image(u, log), image(v, log), image(v - u, True)

    wave = dict(cmap="magma", vmin=-6, vmax=0) if log else dict(cmap="seismic", vmin=-1, vmax=1)
    styles = wave, wave, dict(cmap="magma", vmin=-8, vmax=0)
    titles = "SEM complet", "SEM (region) + modele reduit", "erreur (log10)"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    plots = []
    for ax, data, style, title in zip(axes, images(0), styles, titles):
        plots.append(ax.imshow(data, extent=(0, p.mesh.lengths[0], p.mesh.lengths[1], 0), aspect="auto", **style))
        fig.colorbar(plots[-1], ax=ax, shrink=0.85)
        draw_region(ax, p.region, color="w" if style["cmap"] == "magma" else "k", ls="--", lw=1)
        ax.plot(demo.x_s, p.source_y, "*", color="gold", mec="k", ms=10)
        ax.set(xlabel="x (m)", title=title)
    axes[0].set_ylabel("profondeur y (m)")
    suptitle = fig.suptitle("")

    def update(i):
        """Passe a l'image i du film."""
        for plot, data in zip(plots, images(i)):
            plot.set_data(data)
        n = demo.frame_steps[i] - 1
        suptitle.set_text(f"Pire source de test ({demo.label}) - t = {demo.t[n]:.3f} s - "
                          f"erreur cumulee {cumulated[n]:.1e}")

    FuncAnimation(fig, update, frames=len(demo.frames)).save(path, writer="pillow", fps=GIF_FPS, dpi=GIF_DPI)
    plt.close(fig)


# ============================================================ programme principal
def run(a):
    """Etude complete : probleme, bases, erreurs, puis tableaux, figures, temps de calcul et GIF."""
    p = build_problem(a)
    candidates, t_simulations = training_snapshots(p, a)
    bases, sigma = build_bases(p, a, candidates)
    evaluate(p, bases, a.taille_lot)
    print_errors(bases, p.configs, a.methode)
    write_csv(a.output / "resultats.csv", results_rows(p, bases))
    plot_errors(a.output / "compressibilite.png", p, bases, a.methode)
    plot_energy(a.output / "energie_cumulee.png", bases, sigma, a.methode)

    # Comparaison des methodes a taille de base egale
    print(f"\nBases de taille N = {a.n_demo}")
    demo_bases = same_size_bases(p, a, candidates)
    evaluate(p, demo_bases, a.taille_lot)
    print_same_size(demo_bases, a.n_demo)
    plot_error_vs_position(a.output / "erreur_position_source.png", p, demo_bases, a.methode)
    # Pire source de chaque methode, rejouee pour l'erreur en fonction du temps et les GIF
    frame_steps = np.unique(np.round(np.linspace(1, p.nsteps, GIF_FRAMES)).astype(int))
    demos = {method: simulate_worst_source(p, family_of(demo_bases, "region_SEM+reduit", method)[0], frame_steps)
             for method in a.methode}
    plot_error_vs_time(a.output / "erreur_temps.png", demos)
    if a.temps:
        rows = timing_rows(p, a, bases, candidates, t_simulations)
        print_timing(rows)
        write_csv(a.output / "temps.csv", rows, ".3g")
    if a.gif:
        for method, demo in demos.items():
            make_gif(a.output / f"propagation_{method}_lineaire.gif", p, demo, log=False)
            make_gif(a.output / f"propagation_{method}_log.gif", p, demo, log=True)
    print(f"\nFigures et donnees : {a.output.resolve()}")


class Tee:
    """Ecrit a la fois a l'ecran et dans un fichier."""

    def __init__(self, *streams):
        """streams : flux de sortie (ecran, fichier)."""
        self.streams = streams

    def write(self, text):
        """Ecrit le texte dans tous les flux."""
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        """Vide les tampons de tous les flux."""
        for stream in self.streams:
            stream.flush()


def run_logged(run, a, log_name="execution.log"):
    """Lance run(a) ; tout ce qui s'affiche est aussi ecrit dans a.output/log_name."""
    a.output.mkdir(parents=True, exist_ok=True)
    with open(a.output / log_name, "w") as log, redirect_stdout(Tee(sys.stdout, log)):
        run(a)


if __name__ == "__main__":
    run_logged(run, parse_args())
