r"""Interpolation de bases reduites sur la variete de Grassmann (cours, algorithme 4).

Les bases Phi sont orthonormees pour <x, y>_w = x^T diag(w) y (Phi^T W Phi = I), comme celles de pod_svd. Les calculs
se font sur Phi~ = sqrt(w) Phi (cadre euclidien du cours) et le resultat revient par Phi = Phi~ / sqrt(w) ; les vecteurs
tangents Psi sont stockes de la meme facon.

    angles  : cos beta_i = valeurs singulieres de Phi0~^T Phi1~
    Log     : Phi1~^T Phi0~ = Q S R^T, (I - Phi0~ Phi0~^T) Phi1~ Q R^T = U Sigma V^T, Log = U arcsin(Sigma) V^T
    Exp     : Psi~ = U Theta V^T, Exp = Phi0~ V cos(Theta) V^T + U sin(Theta) V^T

Deux interpolateurs, qui donnent la meme base : GrassmannInterpolator calcule sur tous les ddl ;
CompactGrassmannInterpolator calcule dans l'espace des bases voisines, pour un cout en ligne independant du nombre de
ddl.
"""
from types import SimpleNamespace

import numpy as np

from utilities2D.sem.kernels import lagrange_basis


class GrassmannDomainError(ValueError):
    """Bases trop eloignees : un angle principal est trop proche de pi/2 pour que Log et Exp soient fiables."""


def orthonormalize(B, w):
    """Base w-orthonormee de span(B), par QR ; diag(R) > 0 pour rester proche de B."""
    sq = np.sqrt(w)[:, None]
    q, r = np.linalg.qr(sq * B)
    return q * np.where(np.diag(r) < 0, -1.0, 1.0) / sq


def principal_angles(P0, P1, w):
    """Angles principaux entre span(P0) et span(P1), croissants. Les petits angles sont calcules par leur sinus
    (arccos est mal conditionne pres de 1)."""
    sq = np.sqrt(w)[:, None]
    A, B = sq * P0, sq * P1
    C = A.T @ B
    cos = np.clip(np.linalg.svd(C, compute_uv=False), 0.0, 1.0)
    sin = np.clip(np.linalg.svd(B - A @ C, compute_uv=False), 0.0, 1.0)
    return np.where(cos > np.sqrt(0.5), np.arcsin(sin[::-1]), np.arccos(cos))


def largest_angles(bases, w, n, step=1):
    """Plus grand angle principal entre les bases i et i + step, tronquees a n modes, pour chaque i : proche de 0, les
    deux espaces se ressemblent ; proche de pi/2, une direction de l'un est absente de l'autre."""
    return np.array([principal_angles(P[:, :n], Q[:, :n], w)[-1] for P, Q in zip(bases, bases[step:])])


def left_node(mu, x):
    """Numero i du noeud tel que x soit entre mu[i] et mu[i + 1] (premier ou dernier intervalle si x est dehors)."""
    return int(np.clip(np.searchsorted(mu, x), 1, mu.size - 1)) - 1


def grassmann_log(P0, P1, w):
    """(Psi, beta) : Psi = Log_{span P0}(span P1), tangent en P0, et beta le plus grand angle principal."""
    sq = np.sqrt(w)[:, None]
    A, B = sq * P0, sq * P1
    q, _, rt = np.linalg.svd(B.T @ A)
    B = B @ (q @ rt)                                       # base de span(P1) la plus proche de P0 (Procrustes)
    Z = B - A @ (A.T @ B)
    Z -= A @ (A.T @ Z)                                     # deuxieme projection : tangence aux arrondis pres
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    theta = np.arcsin(np.clip(s, 0.0, 1.0))
    return (u * theta) @ vt / sq, float(theta[0])


def grassmann_exp(P0, Psi, w):
    """Base w-orthonormee de Exp_{span P0}(Psi). GrassmannDomainError si ||Psi||_2 >= pi/2 (Exp n'inverse plus Log)."""
    sq = np.sqrt(w)[:, None]
    A, T = sq * P0, sq * Psi
    T = T - A @ (A.T @ T)
    u, theta, vt = np.linalg.svd(T, full_matrices=False)
    if theta[0] >= np.pi / 2:
        raise GrassmannDomainError(f"||Psi||_2 = {theta[0]:.3f} >= pi/2")
    Y = ((A @ vt.T) * np.cos(theta) + u * np.sin(theta)) @ vt
    return orthonormalize(Y / sq, w)


class GrassmannInterpolator:
    """Base interpolee en x a partir des bases des n_nodes valeurs de mu les plus proches.

    mu : valeurs d'entrainement croissantes ; bases : une base w-orthonormee par valeur, toutes de meme taille.
    Reference (plan tangent) : le noeud le plus proche de x ; interpolation de Lagrange dans ce plan. Leve
    GrassmannDomainError si un angle principal depasse pi/2 - margin. Les logarithmes sont gardes en memoire.

    fallback = True : au lieu de refuser, on recommence avec les 2 noeuds qui encadrent x ; les x concernes sont notes
    dans `fallbacks`. L'erreur n'est levee que si cette interpolation est refusee aussi.
    """

    def __init__(self, mu, bases, w, n_nodes=2, margin=0.1, fallback=False):
        self.mu = np.asarray(mu, dtype=float)
        if np.any(np.diff(self.mu) <= 0):
            raise ValueError("mu doit etre strictement croissant")
        if not 2 <= n_nodes <= self.mu.size:
            raise ValueError("il faut 2 <= n_nodes <= nombre de bases")
        if len(bases) != self.mu.size or len({b.shape for b in bases}) != 1:
            raise ValueError("il faut une base par valeur de mu, toutes de meme taille")
        self.bases, self.w, self.n_nodes, self.margin = bases, w, n_nodes, margin
        self.fallback, self.fallbacks = fallback, set()
        self._logs = {}

    def nodes_for(self, x, n_nodes=None):
        """(noeuds retenus, reference) : l'intervalle qui contient x, elargi du cote le plus proche jusqu'a
        n_nodes noeuds (par defaut, ceux de l'interpolateur)."""
        n, n_nodes = self.mu.size, n_nodes or self.n_nodes
        lo = left_node(self.mu, x)
        hi = lo + 1
        while hi - lo + 1 < n_nodes:
            if hi == n - 1 or (lo > 0 and x - self.mu[lo - 1] <= self.mu[hi + 1] - x):
                lo -= 1
            else:
                hi += 1
        idx = np.arange(lo, hi + 1)
        return idx, int(idx[np.argmin(np.abs(self.mu[idx] - x))])

    def log(self, ref, j):
        """(Psi, beta) : logarithme de la base j dans le plan tangent en la base ref, calcule une seule fois."""
        if (ref, j) not in self._logs:
            self._logs[ref, j] = grassmann_log(self.bases[ref], self.bases[j], self.w)
        return self._logs[ref, j]

    def __call__(self, x):
        """Base w-orthonormee interpolee en x."""
        try:
            return self._interpolate(x, self.n_nodes)
        except GrassmannDomainError:
            if not self.fallback or self.n_nodes == 2:
                raise
        Phi = self._interpolate(x, 2)
        self.fallbacks.add(float(x))
        return Phi

    def _interpolate(self, x, n_nodes):
        """Interpolation en x avec n_nodes noeuds."""
        idx, ref = self.nodes_for(x, n_nodes)
        Psi = np.zeros_like(self.bases[ref])
        for i, j in enumerate(idx):
            alpha = lagrange_basis(x, i, self.mu[idx])
            if j == ref or alpha == 0.0:
                continue
            log, beta = self.log(ref, j)
            if beta > np.pi / 2 - self.margin:
                raise GrassmannDomainError(f"angle {beta:.3f} rad entre mu = {self.mu[ref]:g} et {self.mu[j]:g}")
            Psi += alpha * log
        return grassmann_exp(self.bases[ref], Psi, self.w)


class CompactGrassmannInterpolator(GrassmannInterpolator):
    """Meme base interpolee que GrassmannInterpolator, pour un cout en ligne independant du nombre de ddl.

    Log, Exp et leurs combinaisons restent dans l'espace engendre par les bases des n_nodes noeuds, de dimension
    q <= n_nodes N. Avec Q une base w-orthonormee de cet espace, Phi_i = Q Y_i et la base interpolee est
    Phi(x) = Q Y(x), ou Y(x) (q, N) est l'interpolation des Y_i pour le produit scalaire euclidien de R^q.

    Un bloc par groupe de n_nodes noeuds consecutifs : Q, interp (interpolateur des Y_i) et data = precompute(Q), ou
    precompute projette les operateurs sur Q. Par exemple, avec precompute = lambda Q: Q.T @ (A @ Q), l'operateur reduit
    Phi(x)^T A Phi(x) vaut Y^T data Y :

        interp.prepare()                       # hors ligne : tous les blocs (sinon, chacun a sa premiere utilisation)
        Y, block = interp.coordinates(x)       # en ligne
        A_reduit = Y.T @ block.data @ Y

    Pour des bases emboitees (POD), coordinates_by_size interpole d'un coup plusieurs tailles N avec le meme Q.

    Memoire : une matrice Q (ddl, q) par bloc, soit mu.size - n_nodes + 1 blocs.
    """

    def __init__(self, mu, bases, w, n_nodes=2, margin=0.1, precompute=None, fallback=False):
        super().__init__(mu, bases, w, n_nodes, margin, fallback)
        self.precompute = precompute
        self._blocks = {}
        self.fallbacks_by_size = {}                            # comme fallbacks, {n: ...} pour coordinates_by_size

    def _block(self, first):
        """Bloc des noeuds first a first + n_nodes - 1, construit une seule fois, logarithmes compris."""
        if first not in self._blocks:
            nodes = slice(first, first + self.n_nodes)
            Q = orthonormalize(np.hstack(self.bases[nodes]), self.w)
            WQ = self.w[:, None] * Q
            interp = GrassmannInterpolator(self.mu[nodes], [WQ.T @ Phi for Phi in self.bases[nodes]],
                                           np.ones(Q.shape[1]), self.n_nodes, self.margin, self.fallback)
            interp.fallbacks = self.fallbacks                  # un seul ensemble pour tous les blocs
            for ref in range(self.n_nodes):
                for j in range(self.n_nodes):
                    if j != ref:
                        interp.log(ref, j)
            data = None if self.precompute is None else self.precompute(Q)
            self._blocks[first] = SimpleNamespace(Q=Q, interp=interp, data=data, by_size={})
        return self._blocks[first]

    def prepare(self):
        """Construit tous les blocs a l'avance (partie hors ligne)."""
        for first in range(self.mu.size - self.n_nodes + 1):
            self._block(first)

    def coordinates(self, x):
        """(Y, bloc) : coordonnees Y (q, N) de la base interpolee dans bloc.Q, avec Y^T Y = I."""
        block = self._block(int(self.nodes_for(x)[0][0]))
        return block.interp(x), block

    def coordinates_by_size(self, x, sizes):
        """(liste des Y, bloc) : pour chaque n de sizes, coordonnees Y (q, n) dans bloc.Q de la base interpolee en x a
        partir des n premieres colonnes des bases."""
        block, coordinates = self._block(int(self.nodes_for(x)[0][0])), []
        for n in sizes:
            if n not in block.by_size:
                Y = block.interp.bases
                block.by_size[n] = GrassmannInterpolator(block.interp.mu, [Yi[:, :n] for Yi in Y], np.ones(len(Y[0])),
                                                         self.n_nodes, self.margin, self.fallback)
                block.by_size[n].fallbacks = self.fallbacks_by_size.setdefault(n, set())
            coordinates.append(block.by_size[n](x))
        return coordinates, block

    def __call__(self, x):
        """Base w-orthonormee interpolee en x, sur tous les ddl."""
        Y, block = self.coordinates(x)
        return block.Q @ Y
