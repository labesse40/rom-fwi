"""Verification tests for the 2D SEM kernel (utilities2D.sem.kernels).

These tests pin down the SEM formulation:
  - Legendre-Gauss-Lobatto quadrature (exact weights, sum = 1),
  - mass conservation and Laplacian eigen-accuracy of the (R, M) pencil,
  - edge-aware, diagonal absorbing-boundary damping,
  - K=1 invariance of mass/stiffness (legacy values),
  - mass-term behaviour under Dirichlet conditions,
  - end-to-end propagation agreement with an independent FD oracle.
"""
import numpy as np
import pytest
import scipy.linalg as sla

from utilities2D.sem.kernels import (
    gauss_lobatto_points_weights,
    build_mass_acoustic_sem,
    build_stiffness_acoustic_sem,
    build_damping_sem,
    build_mass_term_sem,
)


class _Shim:
    """Minimal stand-in for the Domain object used by the SEM builders."""
    pass


def make_domain(Lx, Ly, Ix, Iy, K, bc="neumann", freesurface=False):
    d = _Shim()
    d.Ix, d.Iy, d.K = Ix, Iy, K
    d.h = Lx / Ix
    d.boundary_conditions = bc
    d.freesurface = freesurface
    nx, ny = Ix * K + 1, Iy * K + 1
    left = np.arange(0, nx)                       # y = 0 edge
    right = np.arange(nx * Iy * K, nx * ny)       # y = Ly edge
    down = np.arange(Ix * K, nx * ny, nx)          # x = Lx edge
    up = np.arange(0, nx * Iy * K + 1, nx)         # x = 0 edge
    d.boundary_nodes = np.array(
        sorted(set(up.tolist() + down.tolist() + right.tolist() + left.tolist())),
        dtype=np.int64)
    return d


# --------------------------------------------------------------------- quadrature
class TestQuadrature:
    def test_k1_matches_legacy_values(self):
        pts, w = gauss_lobatto_points_weights(1)
        assert np.allclose(pts, [0.0, 1.0])
        assert np.allclose(w, [0.5, 0.5])

    def test_k2_exact_lgl(self):
        pts, w = gauss_lobatto_points_weights(2)
        assert np.allclose(pts, [0.0, 0.5, 1.0])
        assert np.allclose(w, [1 / 6, 2 / 3, 1 / 6])

    def test_k3_exact_lgl(self):
        r5 = 1 / np.sqrt(5)
        pts, w = gauss_lobatto_points_weights(3)
        assert np.allclose(pts, [0.0, (1 - r5) / 2, (1 + r5) / 2, 1.0], atol=1e-12)
        assert np.allclose(w, [1 / 12, 5 / 12, 5 / 12, 1 / 12], atol=1e-12)

    @pytest.mark.parametrize("K", list(range(1, 8)))
    def test_weights_sum_to_one(self, K):
        pts, w = gauss_lobatto_points_weights(K)
        assert np.isclose(w.sum(), 1.0, rtol=1e-12)
        assert pts[0] == 0.0 and pts[-1] == 1.0
        assert np.all(np.diff(pts) > 0)          # strictly ascending
        assert np.all(w > 0)


# ------------------------------------------------------------- mass / stiffness
class TestMassAndStiffness:
    def test_total_mass_conservation(self):
        L, Ix, Iy, K, c = 6.0, 6, 6, 2, 1500.0
        d = make_domain(L, L, Ix, Iy, K)
        model = np.full((Ix, Iy), c)
        M = build_mass_acoustic_sem(d, 1.0 / model ** 2)
        assert np.isclose(M.sum(), L * L / c ** 2, rtol=1e-12)

    def test_pencil_eigenvalues_vs_neumann_laplacian(self):
        """(R, M) pencil spectrum must match the analytic Neumann spectrum."""
        L, Ix, Iy, K, c = 6.0, 6, 6, 2, 1500.0
        d = make_domain(L, L, Ix, Iy, K)
        model = np.full((Ix, Iy), c)
        M = build_mass_acoustic_sem(d, 1.0 / model ** 2).toarray()
        R = build_stiffness_acoustic_sem(d).toarray()
        sq = np.sqrt(M.diagonal())
        mu = np.sort(sla.eigvalsh(R / sq[:, None] / sq[None, :]))
        pi2l = (np.pi / L) ** 2
        exact = np.sort(np.array([0, 1, 1, 2, 4, 4, 5]) * pi2l * c ** 2)
        rel = np.abs(mu[:7] - exact) / np.where(exact == 0, 1.0, exact)
        assert rel[1] < 2e-3            # first non-zero modes within 0.2%
        assert rel.max() < 5e-3

    def test_pencil_second_order_convergence(self):
        """Eigenvalue error must drop ~4x per halving of h (2nd order)."""
        L, c = 6.0, 1500.0
        pi2l = (np.pi / L) ** 2
        errs = []
        for Ix in (6, 12):
            d = make_domain(L, L, Ix, Ix, 2)
            model = np.full((Ix, Ix), c)
            M = build_mass_acoustic_sem(d, 1.0 / model ** 2).toarray()
            R = build_stiffness_acoustic_sem(d).toarray()
            sq = np.sqrt(M.diagonal())
            mu = np.sort(sla.eigvalsh(R / sq[:, None] / sq[None, :]))
            errs.append(abs(mu[1] - pi2l * c ** 2) / (pi2l * c ** 2))
        assert errs[1] < errs[0] / 2.5      # ~4x expected, allow margin

    def test_k1_matrices_match_legacy_fem(self):
        """K=1 element values are invariant (standard bilinear FEM)."""
        L, Ix, Iy, c = 6.0, 6, 6, 1500.0
        d = make_domain(L, L, Ix, Iy, 1)
        model = np.full((Ix, Iy), c)
        M = build_mass_acoustic_sem(d, 1.0 / model ** 2).toarray()
        R = build_stiffness_acoustic_sem(d).toarray()
        h, nx = L / Ix, Ix + 1
        r = nx * 3 + 3                     # interior node
        assert np.isclose(M[r, r], h * h / c ** 2)
        assert np.isclose(R[r, r], 4.0)
        assert np.isclose(R[r, r + 1], -1.0)
        assert np.isclose(R[r, r + nx], -1.0)
        assert np.isclose(R[r, r - 1], -1.0)


# --------------------------------------------------------------------- damping
class TestDamping:
    def _build(self, K):
        L, Ix, Iy, c = 6.0, 6, 6, 2000.0
        d = make_domain(L, L, Ix, Iy, K, bc="abc")
        model = np.full((Ix, Iy), c)
        return build_damping_sem(d, 1.0 / model).toarray(), d, L / Ix, 1 / c, Ix

    def test_damping_is_diagonal_and_boundary_only(self):
        for K in (1, 2):
            S, d, h, m, Ix = self._build(K)
            off = S - np.diag(np.diag(S))
            assert not off.any()                       # lumped -> diagonal
            interior = np.setdiff1d(np.arange(S.shape[0]), d.boundary_nodes)
            assert not S[interior, :].any()            # boundary rows only
            assert np.all(np.diag(S)[d.boundary_nodes] > 0)

    def test_vertical_edge_rows_confined_to_edge(self):
        """K=2 vertical-edge nodes must not couple into the interior
        (regression for the old x-direction-only damping structure).

        Builder indexing is in node units: global = nx*(2*i2 + k2p) + k1p,
        i.e. node (x, y) metres with h=1 lives at nx*(2*y) + x.
        """
        S, d, h, m, Ix = self._build(2)
        nx = 2 * Ix + 1
        # edge node (x=0, y=3): shared by two elements -> shares w2 + w0 = 1/3
        r = nx * 6 + 0
        assert np.isclose(S[r, r], h * m / 3)
        assert np.count_nonzero(S[r]) == 1            # diagonal (lumped)
        # centre node (x=0, y=1.5): single element -> share w1 = 2/3
        rc = nx * 3 + 0
        assert np.isclose(S[rc, rc], h * m * 2 / 3)
        assert np.count_nonzero(S[rc]) == 1

    def test_k1_corner_gets_both_edges(self):
        S, d, h, m, Ix = self._build(1)
        assert np.isclose(S[0, 0], h * m)              # corner: 0.5 + 0.5 shares
        r = 2                                         # y=0 edge, interior of edge
        assert np.isclose(S[r, r], h * m)              # 0.5 + 0.5 from 2 elements


# ------------------------------------------------------------------ mass term
class TestMassTerm:
    def test_dirichlet_keeps_interior_mass(self):
        """Regression: the old `else: data_m[kg] = 0` wiped interior masses."""
        L, Ix, Iy, K = 6.0, 4, 4, 1
        d = make_domain(L, L, Ix, Iy, K, bc="dirichlet")
        data_m = build_mass_term_sem(d)
        h, nx = L / Ix, Ix + 1
        assert np.isclose(data_m[nx * 1 + 1], h * h)    # interior node keeps mass
        assert np.isclose(data_m[0], 1.0)              # boundary node forced to 1


# --------------------------------------------------------- FD propagation oracle
class TestPropagationOracle:
    def test_point_source_matches_fd(self):
        """End-to-end: SEM (K=2) vs an independent 2nd-order FD solver.

        Homogeneous domain, source and receivers on node positions; the
        comparison window avoids boundary reflections so no BC modelling
        is required on either side.
        """
        Ldom, c2k, f0, t0_src, Twin = 200.0, 2000.0, 15.0, 0.08, 0.14
        src = (100, 100)
        recvs = [(100, 150), (150, 100), (125, 125)]

        def ricker(t):
            a = np.pi * f0 * (t - t0_src)
            return (1 - 2 * a * a) * np.exp(-a * a)

        # --- FD oracle: dx = 1 m, dt = 5e-5 s
        nxf = int(Ldom) + 1
        dtf = 5e-5
        nf = int(Twin / dtf) + 1
        p_prev = np.zeros((nxf, nxf))
        p_curr = np.zeros((nxf, nxf))
        coef = (c2k * dtf / 1.0) ** 2
        fd = np.zeros((len(recvs), nf))
        for n in range(nf):
            s = ricker(n * dtf)
            lap = (np.roll(p_curr, 1, 0) + np.roll(p_curr, -1, 0)
                   + np.roll(p_curr, 1, 1) + np.roll(p_curr, -1, 1) - 4 * p_curr)
            p_next = 2 * p_curr - p_prev + coef * lap
            p_next[src] += coef * s
            for k, (rx, ry) in enumerate(recvs):
                fd[k, n] = p_curr[rx, ry]
            p_prev, p_curr = p_curr, p_next

        # --- SEM: h = 2 m, K = 2 (nodes at every integer metre), dt = 1e-4 s
        Ix = Iy = 100
        dts = 1e-4
        ns = int(Twin / dts) + 1
        d = make_domain(Ldom, Ldom, Ix, Iy, 2)
        model = np.full((Ix, Iy), c2k)
        M = build_mass_acoustic_sem(d, 1.0 / model ** 2)
        R = build_stiffness_acoustic_sem(d)
        mdiag = M.diagonal()
        nxn = 2 * Ix + 1

        def gidx(x, y):
            return y * nxn + x

        snode = gidx(*src)
        rnodes = [gidx(*r) for r in recvs]
        p_prev = np.zeros(M.shape[0]); p_curr = np.zeros(M.shape[0])
        F = np.zeros(M.shape[0])
        sem = np.zeros((len(rnodes), ns))
        for n in range(ns):
            F[:] = 0.0
            F[snode] = ricker(n * dts)
            rhs = 2 * mdiag * p_curr - mdiag * p_prev - (dts ** 2) * (R @ p_curr) + (dts ** 2) * F
            p_next = rhs / mdiag
            for k, rn in enumerate(rnodes):
                sem[k, n] = p_curr[rn]
            p_prev, p_curr = p_curr, p_next

        # FD sampled at 2x rate -> take every 2nd sample (aligned at t = 0)
        fd2 = fd[:, ::2]
        nmin = min(fd2.shape[1], sem.shape[1])

        def nrm(a):
            return a / (np.max(np.abs(a)) + 1e-30)

        # SEM (spectral, K=2) and FD are two different second-order schemes:
        # their dispersion differs by O((k h)^2) even when both are correct,
        # so the shape criterion is loose. Timing (first break) is the strict
        # physical check; dispersion accuracy is pinned separately by the
        # eigenvalue test against the analytic Laplacian spectrum.
        for k in range(len(recvs)):
            a, b = nrm(sem[k, :nmin]), nrm(fd2[k, :nmin])
            l2_rel = np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2))
            assert l2_rel < 2e-2, f"receiver {recvs[k]}: l2_rel={l2_rel:.4f}"
            # first-break times must agree to within one SEM sample
            t_sem = np.argmax(np.abs(sem[k]) > 0.1 * np.max(np.abs(sem[k])))
            t_fd = np.argmax(np.abs(fd2[k]) > 0.1 * np.max(np.abs(fd2[k])))
            assert abs(t_sem - t_fd) <= 1
