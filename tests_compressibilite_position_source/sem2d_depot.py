r"""Equation d'onde acoustique 2D avec le solveur SEM du depot (utilities2D), pour les scripts de ce dossier.

    (1/c^2) u_tt - Delta u = f                 dans Omega = [0,lx] x [0,ly]   (y = profondeur)
    d_n u + (1/c) u_t = 0                      sur les aretes absorbantes (ABC d'ordre 1)
    u = 0                                      sur les aretes de Dirichlet
    d_n u = 0                                  sur les autres aretes (Neumann)

Semi-discretisation M u'' + S u' + R u = F(t), leapfrog :
    (M + dt/2 S) u^{n+1} = (2M - dt^2 R) u^n - (M - dt/2 S) u^{n-1} + dt^2 F^n.

La discretisation vient du depot :
  * M, R, S et les poids W : utilities2D.sem.kernels (build_mass_acoustic_sem, build_stiffness_acoustic_sem,
    build_damping_sem), assembles sur un utilities2D.sem.mesh.Domain ;
  * pas de temps : utilities2D.solvers.acoustic.AcousticSolver2D.execute() (factorisation de M + dt/2 S,
    champs Pn0/Pn1/Pn2 en float32, surface libre par mise a zero de la ligne y = 0) ;
  * points et poids GLL : utilities2D.sem.kernels.gauss_lobatto_points_weights (sur [0, 1]).
Ce module fournit la definition du probleme (modeles de vitesse, ondelette de Ricker, geometrie du maillage, source
repartie), une interface commune (SEM2DSolver) et une seule boucle en temps propre a ces scripts : Leapfrog, le meme
schema en float64 pour un lot de sources (champs du depot en float32, une source a la fois).

Contraintes du solveur du depot (une configuration non disponible leve une exception) :
  * elements CARRES (hx = hy) ;
  * conditions aux limites : uniquement
        - rien                          -> "neumann"
        - Dirichlet sur les 4 aretes    -> "dirichlet"
        - ABC sur les 4 aretes          -> "abc"
        - ABC + Dirichlet en y = 0      -> "abc" + freesurface=True
  * vitesse CONSTANTE PAR ELEMENT (un scalaire par maille, comme le modele FWI du depot) :
        - fonction c(x, y)              -> valeur au centre de l'element
        - scalaire                      -> vitesse uniforme
    Un modele lisse est donc approche par une constante par maille (erreur de modele en O(h^2)) ; un modele
    constant par morceaux aligne sur les aretes d'elements est represente exactement ;
  * champs d'onde stockes en float32 : precision relative ~1e-7 par pas, l'erreur d'arrondi s'accumule sur les
    longues simulations (energie conservee a ~1e-7 pres, plancher ~1e-5 apres quelques milliers de pas).

Le depot n'injecte que des sources ponctuelles (interpolation de Lagrange) : la source repartie
F_j(t) = W_j f(x_j, t) (quadrature GLL) est ecrite directement dans le vecteur F du solveur avant chaque pas.

Conventions (identiques dans le depot) : element de reference [0, 1]^2, element physique [x0, x0+h]^2 ;
numerotation globale g = ix + nx iy (x le plus rapide), element e = ex + Ix ey, local = i + (r+1) j.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from math import prod
from typing import Callable, Iterator

import numba
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from mpi4py import MPI
from numpy.polynomial.hermite_e import hermeval

from utilities2D.sem.kernels import (build_damping_sem, build_mass_acoustic_sem, build_stiffness_acoustic_sem,
                                     gauss_lobatto_points_weights)
from utilities2D.sem.mesh import Domain
from utilities2D.solvers.acoustic import AcousticSolver2D

Array = np.ndarray
# Les fonctions de (x, y) sont vectorisees : elles recoivent et renvoient des tableaux.
Source = Callable[[Array, Array, float], Array]           # source(x, y, t)
WaveSpeed = float | Callable[[Array, Array], Array]

# Les "faces" d'un domaine 2D sont ses 4 aretes.
FACES = ("x_min", "x_max", "y_min", "y_max")
VELOCITY_MODEL_TYPES = ("constant", "layers", "gradient_vertical",
                        "gradient_horizontal", "gaussian", "layers6_sand_block")


# --------------------------------------------------------------------------- maillage
@dataclass(frozen=True)
class CartesianQuadMesh:
    """Maillage regulier de [0, lx] x [0, ly] en ex x ey quadrangles Q_r CARRES, noeuds GLL du depot."""

    elements: tuple[int, int]
    degree: int
    lengths: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        if len(self.elements) != 2 or len(self.lengths) != 2:
            raise ValueError("elements et lengths doivent avoir 2 composantes")
        if any(n < 1 for n in self.elements) or self.degree < 1:
            raise ValueError("elements et degree doivent etre positifs")
        if any(length <= 0 for length in self.lengths):
            raise ValueError("Les dimensions doivent etre positives")
        hx, hy = self.h
        if abs(hx - hy) / hx >= 1e-8:
            raise ValueError(f"le solveur du depot impose des elements carres : hx = {hx:g}, hy = {hy:g} "
                             f"(choisir elements tels que lx / ex = ly / ey)")

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(n * self.degree + 1 for n in self.elements)

    @property
    def ndof(self) -> int:
        return prod(self.shape)

    @property
    def h(self) -> tuple[float, float]:
        return (self.lengths[0] / self.elements[0], self.lengths[1] / self.elements[1])

    @property
    def coordinates(self) -> Array:
        """Tableau (ndof, 2) des coordonnees des noeuds GLL, ordre global."""
        pts, _ = gauss_lobatto_points_weights(self.degree)
        axes = []
        for length, count in zip(self.lengths, self.elements):
            h = length / count
            axes.append(np.concatenate([(e + (pts if e == 0 else pts[1:])) * h for e in range(count)]))
        xx, yy = np.meshgrid(axes[0], axes[1], indexing="xy")
        return np.column_stack([xx.ravel(), yy.ravel()])

    def element_dofs(self) -> Array:
        """Table (n_elem, (r+1)^2) des ddl globaux ; local = i + n j (i rapide), element = ex + Ix ey."""
        r, n = self.degree, self.degree + 1
        nx = self.shape[0]
        ex, ey = np.meshgrid(np.arange(self.elements[0]), np.arange(self.elements[1]), indexing="xy")
        ex, ey = ex.ravel(), ey.ravel()
        j, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        i, j = i.ravel(), j.ravel()
        return (ex[:, None] * r + i) + nx * (ey[:, None] * r + j)

    def domain(self, bound: str = "neumann", freesurface: bool = False) -> Domain:
        """Domain du depot correspondant a ce maillage."""
        (Lx, Ly), (Ix, Iy) = self.lengths, self.elements
        return Domain(Lx=float(Lx), Ix=int(Ix), Ly=float(Ly), Iy=int(Iy), K=int(self.degree),
                      boundary_conditions=bound, freesurface=freesurface)


# --------------------------------------------------------------------------- definition du probleme
def ricker(t: float, f0: float, t0: float | None = None) -> float:
    """Valeur de l'ondelette de Ricker (``t0=1.2/f0`` par defaut)."""
    f0 = float(f0)
    if not np.isfinite(f0) or f0 <= 0.0:
        raise ValueError("f0 doit etre strictement positif et fini")
    t0 = 1.2 / f0 if t0 is None else float(t0)
    a = (np.pi * f0 * (float(t) - t0)) ** 2
    return float((1.0 - 2.0 * a) * np.exp(-a))


def sand_block_extent(Lx: float, Ly: float) -> tuple[float, float, float]:
    """Bloc de sable du modele ``layers6_sand_block`` : (x_gauche, x_droite, cote). Il occupe
    [x_gauche, x_droite] x [0, cote] (carre, centre en x, affleurant la surface)."""
    side = min(Lx, Ly) / 3.0
    left = (Lx - side) / 2.0
    return left, left + side, side


def velocity_field(model_type: str, X, Y, c_value: float, Lx: float, Ly: float) -> Array:
    """Champ de vitesse 2D aux points ``(X, Y)`` (``Y`` = profondeur). Modeles : ``VELOCITY_MODEL_TYPES``."""
    if model_type not in VELOCITY_MODEL_TYPES:
        raise ValueError(f"modele inconnu {model_type!r}; choix : {VELOCITY_MODEL_TYPES}")
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if X.shape != Y.shape:
        raise ValueError("X et Y doivent avoir la meme forme")
    c_value, Lx, Ly = float(c_value), float(Lx), float(Ly)
    if not np.isfinite(c_value) or c_value <= 0.0:
        raise ValueError("c_value doit etre strictement positif et fini")
    if not np.isfinite(Lx) or not np.isfinite(Ly) or Lx <= 0.0 or Ly <= 0.0:
        raise ValueError("Lx et Ly doivent etre strictement positifs et finis")

    c = np.full(X.shape, c_value, dtype=float)
    if model_type == "constant":
        return c
    if model_type == "layers":
        y1, y2 = Ly / 3.0, 2.0 * Ly / 3.0
        return c_value * np.where(Y < y1, 1.0, np.where(Y < y2, 1.5, 2.0))
    if model_type == "gradient_vertical":
        return c_value * (0.7 + 0.6 * Y / Ly)
    if model_type == "gradient_horizontal":
        return c_value * (0.7 + 0.6 * X / Lx)
    if model_type == "layers6_sand_block":
        # Six couches horizontales d'epaisseur egale, vitesse croissante avec la profondeur ; bloc de sable
        # carre, centre en x, affleurant la surface (Y = 0), dont la vitesse remplace celle des couches.
        layer_factors = np.array((1.0, 1.2, 1.4, 1.6, 1.8, 2.0))
        layer_index = np.clip((6.0 * Y / Ly).astype(int), 0, 5)
        c = c_value * layer_factors[layer_index]
        sand_left, sand_right, sand_side = sand_block_extent(Lx, Ly)
        in_sand = (X >= sand_left) & (X <= sand_right) & (Y >= 0.0) & (Y <= sand_side)
        return np.where(in_sand, 0.8 * c_value, c)
    sigma = min(Lx, Ly) / 6.0
    gaussian = np.exp(-((X - Lx / 2.0) ** 2 + (Y - Ly / 2.0) ** 2) / (2.0 * sigma**2))
    return c_value * (1.0 + 0.5 * gaussian)


# --------------------------------------------------------------------------- operateurs du depot
def _diag(A) -> Array:
    """Diagonale d'une matrice du depot, en verifiant qu'elle est diagonale (masse condensee GLL)."""
    d = np.asarray(A.diagonal(), dtype=float)
    off = (A - sp.diags(d)).tocsr()
    off.eliminate_zeros()
    if off.nnz and np.abs(off.data).max() > 1e-14 * max(np.abs(d).max(), 1e-300):
        raise RuntimeError("matrice du depot non diagonale")
    return d


def _boundary_mode(abc_faces, dirichlet_faces) -> tuple[str, bool]:
    """(bound, freesurface) du depot correspondant aux aretes demandees."""
    d = set(dirichlet_faces)
    a = set(abc_faces) - d
    if not d and not a:
        return "neumann", False
    if d == set(FACES) and not a:
        return "dirichlet", False
    if not d and a == set(FACES):
        return "abc", False
    if d == {"y_min"} and a == set(FACES) - {"y_min"}:
        return "abc", True
    raise NotImplementedError(f"solveur du depot : combinaison de bords non disponible "
                              f"(abc = {sorted(a)}, dirichlet = {sorted(d)})")


@dataclass
class SEM2DOperators:
    """Operateurs du depot independants de c : R (csr, Neumann), W (poids GLL assembles), coordonnees."""

    mesh: CartesianQuadMesh
    R: sp.csr_matrix
    W: Array
    coordinates: Array
    element_ids: Array

    def element_speed(self, c: WaveSpeed) -> Array:
        """Vitesse constante par element, (n_el,), element e = ex + Ix ey (cf. docstring du module)."""
        if callable(c):
            c = c(*self.coordinates[self.element_ids].mean(axis=1).T)
        vals = np.full(self.element_ids.shape[0], c, dtype=float)
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
            raise ValueError("la vitesse c doit etre strictement positive et finie partout")
        return vals


def assemble_operators(mesh: CartesianQuadMesh) -> SEM2DOperators:
    """R et W par les noyaux du depot (domaine Neumann : pas de modification des lignes de bord)."""
    dom = mesh.domain("neumann")
    R = build_stiffness_acoustic_sem(dom).tocsr()
    R.eliminate_zeros()
    W = _diag(build_mass_acoustic_sem(dom, np.ones(tuple(mesh.elements))))
    return SEM2DOperators(mesh=mesh, R=R, W=W, coordinates=mesh.coordinates, element_ids=mesh.element_dofs())


# --------------------------------------------------------------------------- solveur
class SEM2DSolver:
    """Equation des ondes avec le solveur du depot : operateurs assembles par utilities2D, pas de temps par
    AcousticSolver2D.execute().

    Attributs : ``mass``, ``damping`` (diagonales de M et S), ``stiffness`` (R, csr), ``dirichlet_mask``,
    ``c_element`` (vitesse par element vue par le depot), ``c`` (vitesse nodale, moyenne des elements voisins,
    pour l'affichage), ``ops`` (R, W, coordonnees).
    """

    def __init__(self, mesh: CartesianQuadMesh, wave_speed: WaveSpeed = 1.0,
                 abc_faces: tuple[str, ...] = (), dirichlet_faces: tuple[str, ...] = (),
                 operators: SEM2DOperators | None = None) -> None:
        if not (set(abc_faces) | set(dirichlet_faces)) <= set(FACES):
            raise ValueError(f"faces valides : {FACES}")
        self.mesh = mesh
        self.bound, self.freesurface = _boundary_mode(abc_faces, dirichlet_faces)
        self.ops = operators if operators is not None else assemble_operators(mesh)
        self.dirichlet_faces = tuple(dirichlet_faces)
        self.abc_faces = tuple(f for f in abc_faces if f not in self.dirichlet_faces)
        self.coordinates = self.ops.coordinates
        self.domain = mesh.domain(self.bound, self.freesurface)

        self.c_element = self.ops.element_speed(wave_speed)
        Ix, Iy = mesh.elements
        model = self.c_element.reshape(Iy, Ix).T                       # model[i1, i2] des noyaux du depot
        self.mass = _diag(build_mass_acoustic_sem(self.domain, 1.0 / model**2))
        self.stiffness = build_stiffness_acoustic_sem(self.domain).tocsr()
        self.stiffness.eliminate_zeros()
        if self.bound == "abc":
            self.damping = _diag(build_damping_sem(self.domain, 1.0 / model))
        else:
            self.damping = np.zeros(mesh.ndof)

        self.dirichlet_mask = np.zeros(mesh.ndof, dtype=bool)
        if self.bound == "dirichlet":
            self.dirichlet_mask[np.asarray(self.domain.boundary_nodes, dtype=int)] = True
        elif self.freesurface:
            self.dirichlet_mask[np.asarray(self.domain.upper_nodes, dtype=int)] = True
        self.dirichlet_indices = np.flatnonzero(self.dirichlet_mask)

        ids = self.ops.element_ids
        cnt = np.bincount(ids.ravel(), minlength=mesh.ndof)
        self.c = np.bincount(ids.ravel(), weights=np.repeat(self.c_element, ids.shape[1]),
                             minlength=mesh.ndof) / cnt

    # ------------------------------------------------------------------ source
    def source_vector(self, time: float = 0.0, source: Source | None = None) -> Array:
        """F_j(t) = W_j f(x_j, t) (quadrature GLL). source(x, y, t) -> (ndof,)."""
        if source is None:
            return np.zeros(self.mesh.ndof)
        return self.ops.W * source(*self.coordinates.T, time)

    # ------------------------------------------------------------------ pas de temps
    def stable_dt(self, safety: float = 0.9) -> float:
        """dt_max = 2 / sqrt(lambda_max(M^-1 R)) sur les ddl libres (Lanczos), fois `safety`."""
        free = np.flatnonzero(~self.dirichlet_mask)
        inv_sqrt = 1.0 / np.sqrt(self.mass[free])
        a = self.stiffness[free][:, free]
        op = spla.LinearOperator(a.shape, matvec=lambda v: inv_sqrt * (a @ (inv_sqrt * v)), dtype=float)
        lam = spla.eigsh(op, k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0]
        return safety * 2.0 / np.sqrt(lam)

    def repo_solver(self, dt: float, steps: int) -> AcousticSolver2D:
        """AcousticSolver2D du depot initialise pour ce maillage, ce modele, ces bords et ce dt (sans source
        ponctuelle ni recepteur : le second membre est ecrit dans ``.F`` a chaque pas)."""
        (Lx, Ly), (Ix, Iy) = self.mesh.lengths, self.mesh.elements
        s = AcousticSolver2D(dt=float(dt), min_time=0.0, max_time=float(steps * dt), source_type="ricker2",
                             source_freq=1.0, L=[float(Lx), float(Ly)], Nxy=[int(Ix), int(Iy)],
                             K=int(self.mesh.degree), bound=self.bound, freesurface=self.freesurface)
        with contextlib.redirect_stdout(io.StringIO()):                  # "Initializing solver"
            s.initialize(rank=0, comm=MPI.COMM_WORLD, vel=self.c_element.copy())
        s.compute_src_and_rcv_constants(sources_coords=[], receivers_coords=[])
        s.init_fields(nxyr=0)
        return s

    def simulate(self, initial: Array, dt: float, steps: int, source: Source | None = None,
                 callback: Callable[[int, float, Array], None] | None = None) -> Iterator[Array]:
        """Genere u^0, ..., u^steps, un appel a AcousticSolver2D.execute() par pas.

        Etat initial, sans vitesse : u^0 = ``initial``, u^{-1} = u^0 + dt^2/2 a^0 avec a^0 = M^{-1}(F^0 - R u^0)
        (initialisation d'ordre 2 ; le depot seul part toujours du repos u^{-1} = u^0 = 0).
        """
        if initial.shape != (self.mesh.ndof,):
            raise ValueError("initial doit avoir la taille mesh.ndof")
        s = self.repo_solver(dt, steps)
        current = initial.astype(float, copy=True)
        current[self.dirichlet_indices] = 0.0
        acc = (self.source_vector(0.0, source) - self.stiffness @ current) / self.mass
        acc[self.dirichlet_indices] = 0.0
        previous = current + 0.5 * dt**2 * acc
        # execute() fait d'abord tourner (Pn0, Pn1, Pn2) <- (Pn1, Pn2, Pn0) puis calcule Pn2 :
        # a l'entree d'un pas, u^n est dans Pn2 et u^{n-1} dans Pn1 (et leurs copies float64 _cP2, _cP1).
        s.Pn2[:] = current
        s.Pn1[:] = previous
        np.copyto(s._cP2, s.Pn2)
        np.copyto(s._cP1, s.Pn1)
        yield np.asarray(s.Pn2, dtype=float).copy()
        for n in range(steps):
            s.F[:] = self.source_vector(n * dt, source)                  # F^n sert a calculer u^{n+1}
            s.execute(timesample=n)
            out = np.asarray(s.Pn2, dtype=float).copy()
            if callback is not None:
                callback(n + 1, (n + 1) * dt, out)
            yield out

    def energy(self, current: Array, previous: Array, dt: float) -> float:
        """Energie discrete conservee par le leapfrog (sans source ni ABC) :
        E^{n+1/2} = 1/2 |u^{n+1}-u^n|_M^2 / dt^2 + 1/2 (u^{n+1})^T R u^n."""
        dv = current - previous
        return float(0.5 * dv @ (self.mass * dv) / dt**2 + 0.5 * current @ (self.stiffness @ previous))


# --------------------------------------------------------------------------- simulation par lots de sources
# Meme schema que SEM2DSolver.simulate, en float64 et pour plusieurs sources a la fois. `p` est l'objet construit par
# compressibilite_wave_equation.build_problem (operateurs restreints aux ddl libres, dt, ft, snap, sources).
def source_matrix(p, x_sources, order=0):
    """Second membre spatial g de l'equation pour chaque position x_s : tableau (ddl, source).

    order = 0 : la source gaussienne W exp(-|x - x_s|^2 / (2 sigma^2)). order = k >= 1 (MOR-TL) : sa derivee k-ieme par
    rapport a x_s, ou apparait le polynome d'Hermite He_k ; simuler avec cette source donne d^k u / dx_s^k."""
    x, y = p.mesh.coordinates[p.free].T
    xi, eta = (x[:, None] - x_sources) / p.sigma, (y[:, None] - p.source_y) / p.sigma
    return p.W[:, None] * hermeval(xi, [0] * order + [1]) / p.sigma ** order * np.exp(-(xi ** 2 + eta ** 2) / 2)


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
