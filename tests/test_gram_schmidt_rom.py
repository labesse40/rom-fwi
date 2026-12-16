"""Equivalence tests for the MOR-TL order-reduction machinery
(utilities2D.solvers.rom).

The batched Gram-Schmidt pipeline (gram_schmidt_mpi_buffer,
modified_gram_schmidt_mpi) is validated against an
independent, brute-force re-implementation of the same algorithm written
directly from its mathematical definition. These tests hold for any
implementation that claims to compute the same thing: identical accepted
sets, identical snapshot times, identical basis rows (to rounding).

Serial run: pytest tests/test_gram_schmidt_rom.py
"""
import os

import numpy as np
import pytest

from mpi4py import MPI

from utilities2D.solvers import AcousticSolver2DRom

COMM = MPI.COMM_SELF  # serial test: world of one


# --------------------------------------------------------------- brute-force refs
def ref_reorth(R, nodes, phi, times, eps):
    """Brute-force re-orthogonalization sweep of a basis (serial reference)."""
    out_phi, out_t = [], []
    for i in range(len(phi)):
        v = phi[i].copy()
        w = R.dot(v)
        n0 = float(np.dot(v[nodes], w[nodes]))
        n = n0
        success = True
        for j in range(len(out_phi)):
            q = out_phi[j]
            spq = float(np.dot(q[nodes], w[nodes]))
            n -= spq * spq
            if n < n0 * eps:
                success = False
                break
            elif abs(spq) > 1e-8:
                v = v - spq * q
        if success and n > n0 * eps:
            temp = R.dot(v)
            spv = float(np.dot(v[nodes], temp[nodes]))
            out_phi.append(v / np.sqrt(spv))
            out_t.append(times[i])
    return out_phi, out_t


def ref_buffer_gs(R, nodes, snapshots, times, eps, reorth_every=10):
    """Reference for AcousticSolver2DRom.gram_schmidt_mpi_buffer (serial)."""
    phi, tstore = [], []
    for i in range(len(snapshots)):
        v = snapshots[i].copy()
        w = R.dot(v)
        n0 = float(np.dot(v[nodes], w[nodes]))
        n = n0
        success = True
        for j in reversed(range(len(phi))):
            q = phi[j]
            spq = float(np.dot(q[nodes], w[nodes]))
            n -= spq * spq
            if n < eps * n0:
                success = False
                break
            v = v - spq * q
        if success and n > eps * n0:
            temp = R.dot(v)
            spv = float(np.dot(v[nodes], temp[nodes]))
            phi.append(v / np.sqrt(spv))
            tstore.append(times[i])
            if len(phi) % reorth_every == 0:
                phi, tstore = ref_reorth(R, nodes, phi, tstore, eps)
    return phi, tstore


def ref_final_mgs(R, nodes, A, eps):
    """Reference for AcousticSolver2DRom.modified_gram_schmidt_mpi (serial)."""
    phi = []
    Ac = A.copy()
    for k in range(A.shape[0]):
        v = Ac[k].copy()
        w = R.dot(v)
        n0 = float(np.dot(v[nodes], w[nodes]))
        if n0 < eps:
            continue
        r = np.sqrt(n0)
        phi.append(v / r)
        w /= r
        for i in range(k + 1, Ac.shape[0]):
            sp = float(np.dot(w[nodes], Ac[i, nodes]))
            Ac[i, :] = Ac[i, :] - sp * (v / r)
    return phi


# --------------------------------------------------------------------- fixture
@pytest.fixture(scope="module")
def solver():
    L, Ix, Iy, K = 40.0, 20, 20, 2
    c = 2000.0
    s = AcousticSolver2DRom(
        dt=1e-4, min_time=0.0, max_time=0.1,
        source_type="ricker2", source_freq=15.0,
        L=[L, L], Nxy=[Ix, Iy], K=K, bound="abc",
        order_frechet=1, order_gs=1, epsilon_gs=0.05, buffer_size_gs=12,
        solver_type="modelling",
    )
    vel = np.full(Ix * Iy, c)
    s.initialize(rank=0, comm=COMM, vel=vel)
    nx = s.subdomain.nx * s.subdomain.ny
    s.shot_id = 0
    # allocate ROM state exactly as set_direction_frechet does (without the
    # h5 perturbation file, which is not needed to exercise the reduction)
    s.size_phi = 50
    s.size_rom_frechet = np.zeros(s.order_frechet + 1, dtype=np.int64)
    s.buffer_rom = np.zeros((s.order_frechet + 1, s.buffer_size, nx), dtype=np.float32)
    s.buffer_time_index = np.zeros((s.order_frechet + 1, s.buffer_size), dtype=np.int64)
    s.buffer_iter = np.zeros(s.order_frechet + 1, dtype=np.int64)
    s.phi_frechet = np.zeros((s.order_frechet + 1, s.size_phi, nx), dtype=np.float32)
    s.snapshots_time = np.zeros((s.order_frechet + 1, s.size_phi), dtype=np.int64)
    s.phi = np.zeros((0, nx), dtype=np.float32)
    return s


def _make_snapshots(s, n, seed, dep_frac=0.3):
    """Random snapshots plus deliberately linearly dependent ones."""
    rng = np.random.default_rng(seed)
    nx = s.phi_frechet.shape[2]
    snaps = rng.standard_normal((n, nx)).astype(np.float32)
    ndep = max(1, int(n * dep_frac))
    # near-duplicates of earlier snapshots (dependent -> must be rejected)
    for j in range(ndep):
        src = rng.integers(0, n - ndep)
        snaps[n - ndep + j] = snaps[src] + 1e-3 * rng.standard_normal(nx).astype(np.float32)
    times = np.arange(1, n + 1) * 20
    return snaps, times


def _reset_state(s):
    s.size_rom_frechet[:] = 0
    s.buffer_iter[:] = 0
    s.phi_frechet[:, :, :] = 0.0
    s.snapshots_time[:, :] = 0
    s.buffer_rom[:, :, :] = 0.0


def _assert_basis_equal(phi_a, times_a, phi_ref, times_ref, tol=1e-9):
    assert len(phi_ref) == len(phi_a), (
        f"accepted basis sizes differ: got {len(phi_a)}, reference {len(phi_ref)}")
    assert list(times_a) == list(times_ref)
    for row, ref in zip(phi_a, phi_ref):
        assert np.allclose(row, ref, atol=tol, rtol=1e-7), (
            f"basis row mismatch, max diff {np.max(np.abs(row - ref)):.2e}")


# ------------------------------------------------------------------------ tests
class TestGramSchmidtBuffer:
    def test_matches_reference(self, solver):
        s = solver
        _reset_state(s)
        snaps, times = _make_snapshots(s, s.buffer_size, seed=42)
        s.buffer_rom[0, :len(snaps)] = snaps
        s.buffer_time_index[0, :len(snaps)] = times
        s.buffer_iter[0] = len(snaps)

        s.gram_schmidt_mpi_buffer(0, COMM)

        m = s.size_rom_frechet[0]
        assert m > 0
        _assert_basis_equal(
            s.phi_frechet[0, :m], s.snapshots_time[0, :m],
            *ref_buffer_gs(s.R, s.subdomain.nodes_list, snaps, times, s.epsilon_gs))

    def test_r_orthonormality(self, solver):
        s = solver
        _reset_state(s)
        snaps, times = _make_snapshots(s, s.buffer_size, seed=1)
        s.buffer_rom[0, :len(snaps)] = snaps
        s.buffer_time_index[0, :len(snaps)] = times
        s.buffer_iter[0] = len(snaps)
        s.gram_schmidt_mpi_buffer(0, COMM)

        nodes = s.subdomain.nodes_list
        Q = s.phi_frechet[0, :s.size_rom_frechet[0]][:, nodes].astype(np.float64)
        Rn = s.R[np.ix_(nodes, nodes)].toarray()
        Gram = Q @ Rn @ Q.T
        assert np.allclose(Gram, np.eye(Gram.shape[0]), atol=1e-8)

    def test_basis_does_not_depend_on_the_buffer_size(self, solver, monkeypatch):
        """Nearly dependent consecutive snapshots (a slowly moving pulse) and
        small thresholds: the basis stays orthonormal, keeps the same size and
        represents every snapshot to epsilon, whatever the buffer size."""
        s = solver
        nodes = s.subdomain.nodes_list
        Rn = s.R[np.ix_(nodes, nodes)]
        n_side = int(np.sqrt(len(nodes)))
        x, y = np.meshgrid(*[np.linspace(0.0, 1.0, n_side)] * 2)
        snaps = np.array([np.exp(-((x - c) ** 2 + (y - 0.5) ** 2) / 0.01).ravel()
                          for c in np.linspace(0.2, 0.8, 200)], dtype=np.float32)
        S = snaps[:, nodes].astype(np.float64)
        norms = np.einsum("ij,ij->i", S, (Rn @ S.T).T)
        for eps in (1e-3, 1e-5):
            monkeypatch.setattr(s, "epsilon_gs", eps)
            sizes = []
            for nb in (1, 4, 12):
                _reset_state(s)
                for first in range(0, len(snaps), nb):
                    block = snaps[first:first + nb]
                    s.buffer_rom[0, :len(block)] = block
                    s.buffer_iter[0] = len(block)
                    s.gram_schmidt_mpi_buffer(0, COMM)
                sizes.append(int(s.size_rom_frechet[0]))
                Q = s.phi_frechet[0, :sizes[-1]][:, nodes].astype(np.float64)
                assert np.allclose(Q @ (Rn @ Q.T), np.eye(len(Q)), atol=1e-6)
                res = S - (S @ (Rn @ Q.T)) @ Q
                ratio = np.einsum("ij,ij->i", res, (Rn @ res.T).T) / norms
                assert ratio.max() <= eps * (1 + 1e-2)
            assert sizes[0] == sizes[1] == sizes[2] > 5


class TestFinalBasis:
    def test_matches_reference(self, solver):
        s = solver
        _reset_state(s)
        s.phi = np.zeros((0, s.phi_frechet.shape[2]), dtype=np.float32)
        snaps, _ = _make_snapshots(s, 30, seed=3, dep_frac=0.4)

        s.modified_gram_schmidt_mpi(snaps.astype(np.float64), COMM)

        m = s.phi.shape[0]
        ref = ref_final_mgs(s.R, s.subdomain.nodes_list,
                            snaps.astype(np.float64), s.epsilon_gs)
        assert m == len(ref), f"final basis size {m} vs reference {len(ref)}"
        for k in range(m):
            # rows are equal up to sign only if arithmetic differs; identical
            # algorithm must match bit-for-bit up to rounding
            assert np.allclose(s.phi[k], ref[k], atol=1e-9, rtol=1e-7), k


# ------------------------------------------------------- capture guard (dirflag)
class TestCaptureDirflagGuard:
    """The order-0 capture and the end-of-window final-basis trigger must
    be forward-only: the backward pass (backward2Donestep reaches execute
    with dirflag="backward") must not leak adjoint snapshots into the
    basis buffer nor fire create_final_basis mid-backward. Runs the real
    solver on a small grid, in a sandbox directory.
    """

    def test_backward_captures_nothing_and_never_fires(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        s = AcousticSolver2DRom(
            dt=1e-4, min_time=0.0, max_time=0.1,
            source_type="ricker2", source_freq=15.0,
            L=[40.0, 40.0], Nxy=[20, 20], K=2, bound="abc",
            solver_type="modelling", order_frechet=0, order_gs=0,
            buffer_size_gs=8,
        )
        vel = np.full(20 * 20, 2000.0)
        s.initialize(rank=0, comm=COMM, vel=vel)
        s.init_fields()
        s.getsrcvalues()  # sets maxfreq (needed by init_basis_capture) + source_value
        s.compute_src_and_rcv_constants(sources_coords=[[20.0, 5.0]],
                                    receivers_coords=[[30.0, 8.0]])
        s.shot_id = 0
        s.set_direction_frechet(None, COMM)  # L=0: capture state, no direction

        # forward steps at the capture cadence (capture_base[0] = 20)
        for n in (0, 20, 40):
            s.execute(timesample=n, dirflag="forward", comm=COMM)
        assert s.buffer_iter[0] == 3
        assert not os.path.exists("phi")

        # backward steps: nothing may be captured, whatever the sample index
        s.execute(timesample=60, dirflag="backward", comm=COMM)
        s.execute(timesample=40, dirflag="backward", comm=COMM)
        assert s.buffer_iter[0] == 3
        assert s.size_rom_frechet[0] == 0

        # end-of-window seen from the backward side (max_cycle = 1000 ->
        # timesample 998): the final-basis trigger must not fire
        s.execute(timesample=998, dirflag="backward", comm=COMM)
        assert s.buffer_iter[0] == 3
        assert s.size_rom_frechet[0] == 0
        assert not os.path.exists("phi")

        # positive control: reaching the end of the window in FORWARD
        # fires the build once and writes the reduced matrices (Mp/Sp as
        # zeros for this directionless L=0 basis)
        for n in range(60, 1000, 20):
            s.execute(timesample=n, dirflag="forward", comm=COMM)
        s.execute(timesample=998, dirflag="forward", comm=COMM)
        reduced = os.path.join("phi", "shot_0", "reduced.npz")
        assert os.path.exists(reduced)
        with np.load(reduced) as z:
            assert set(z.files) == {"M", "S", "Mp", "Sp", "Src", "Rcv"}
            n = s.phi.shape[0]
            assert z["M"].shape == (n, n)
            assert not np.any(z["Mp"]) and not np.any(z["Sp"])
