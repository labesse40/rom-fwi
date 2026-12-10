"""Distributed reduced time loop (AcousticSolver2DRom.run_reduced_forward)
against the reference per-step reduced scheme of AcousticSolver2DRom.execute."""
import numpy as np
from mpi4py import MPI

from utilities2D.solvers.rom import reduced_forward_loop, reduced_row_operators, receiver_samples


def _system(N=40, nsrc=2, nrcv=7, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, N))
    M = G @ G.T / N + np.eye(N)
    H = rng.standard_normal((N, N // 4))
    S = H @ H.T / N
    return M, S, rng.standard_normal((nsrc, N)), rng.standard_normal((nrcv, N)), rng


def _reference(M, S, Src, Rcv, source, dt, tmin, tmax, dt_seismo, nts):
    """forward2D loop + execute() + update_pressure_at_receivers() of the serial ROM path."""
    N = M.shape[0]
    c0, c1 = int(round(tmin / dt)), int(round(tmax / dt))
    time = tmin
    i_mps = np.linalg.inv(M + 0.5 * dt * S)
    an0, an1, an2 = np.zeros(N), np.zeros(N), np.zeros(N)
    P = np.zeros((nts, Rcv.shape[0]))
    for cycle in range(c0, c1):
        F = Src.T @ source[cycle - c0]
        an0, an1 = an1, an2
        rhs = 2 * M @ an1 + dt ** 2 * (F - an1) - (M - 0.5 * dt * S) @ an0
        an2 = i_mps @ rhs
        if (not (int(round(time / dt)) % int(round(dt_seismo / dt)))) and time >= 0.0:
            P[int(round(time / dt_seismo))] = Rcv @ an2
        time += dt
    return P


def test_distributed_loop_matches_serial_scheme():
    M, S, Src, Rcv, rng = _system()
    # negative start time, as after source filtering: the float accumulation
    # of forward2D decides whether the sample at t = 0 is recorded
    dt, dt_seismo, tmin, tmax = 2e-4, 4e-4, -0.00400000000000011, 0.06
    nts = int(round(tmax / dt_seismo)) + 1
    samples = receiver_samples(tmin, tmax, dt, dt_seismo)
    source = rng.standard_normal((len(samples), Src.shape[0]))
    ref = _reference(M, S, Src, Rcv, source, dt, tmin, tmax, dt_seismo, nts)
    N = M.shape[0]
    A, B = reduced_row_operators(M, S, Src, dt, 0, N)
    out = reduced_forward_loop(A, B, Rcv, source, samples, nts, [N], [0], MPI.COMM_SELF)
    assert np.linalg.norm(out - ref) <= 1e-9 * np.linalg.norm(ref)
    assert np.array_equal(np.all(out == 0, axis=1), np.all(ref == 0, axis=1))


def test_row_blocks_assemble_full_propagator():
    M, S, Src, _, _ = _system(N=23, nsrc=1)
    A, B = reduced_row_operators(M, S, Src, 0.03, 0, 23)
    parts = [reduced_row_operators(M, S, Src, 0.03, r0, r1) for r0, r1 in ((0, 8), (8, 15), (15, 23))]
    assert np.allclose(np.vstack([p[0] for p in parts]), A, rtol=1e-12, atol=1e-14)
    assert np.allclose(np.vstack([p[1] for p in parts]), B, rtol=1e-12, atol=1e-14)
