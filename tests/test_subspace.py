"""Subspace search: multi-direction MOR-T_L basis (AcousticSolver2DRom) and
the SubspaceOptimizer variants (utilities2D.optim)."""
import os

import numpy as np
import pytest
from mpi4py import MPI

from utilities2D.optim import SubspaceOptimizer
from utilities2D.optim.linesearch import composite_design, pr_plus_beta, quadratic_fit_nd
from utilities2D.solvers import AcousticSolver2DRom

COMM = MPI.COMM_SELF


# ------------------------------------------------------------ reduced model
IX = IY = 20
THETA0 = 1.0 / 2000.0 ** 2


def _solver():
    s = AcousticSolver2DRom(dt=1e-4, min_time=0.0, max_time=0.1, dt_seismo=2e-4,
                            source_type="ricker2", source_freq=15.0,
                            L=[40.0, 40.0], Nxy=[IX, IY], K=2, bound="abc",
                            solver_type="modelling")
    s.initialize(rank=0, comm=COMM, vel=np.full(IX * IY, 2000.0))
    s.init_fields()
    s.getsrcvalues()
    return s


def _set_theta(s, theta):
    s.velocity = (1.0 / np.sqrt(theta))[s.subdomain.glob_elems]
    s.reinit_solver(COMM)


def _forward(s, rcv):
    s.reset_pressure_at_receivers(len(rcv))
    s.compute_src_and_rcv_constants(sources_coords=[[20.0, 5.0]], receivers_coords=rcv, comm=COMM)
    if s.solver_rom:
        s.run_reduced_forward(COMM)
    else:
        dt, ratio = s.dt, int(round(s.dt_seismo / s.dt))
        for cycle in range(int(round(s.max_time / dt))):
            s.execute(timesample=cycle, comm=COMM)
            if cycle % ratio == 0:
                s.update_pressure_at_receivers(timesample=cycle // ratio)
    tr = s.get_pressure_at_receivers(COMM).copy()
    s.reset_wavefields()
    return tr


def _directions():
    yy, xx = np.meshgrid(np.linspace(0, 1, IY), np.linspace(0, 1, IX), indexing="ij")
    d1 = np.exp(-((xx - 0.4) ** 2 + (yy - 0.5) ** 2) / 0.1).ravel()
    d2 = (np.sin(3 * np.pi * xx) * yy).ravel()
    return [d / np.abs(d).max() for d in (d1, d2)]


def test_two_direction_basis_tracks_both_directions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dirs = _directions()
    rcv = [[x, 8.0] for x in np.linspace(5.0, 35.0, 7)]
    s = _solver()
    s.shot_id = 0
    s.solver_rom = False
    s.order_frechet, s.order_gs, s.epsilon_gs = 1, 1, 0.001
    s.set_direction_frechet(list(dirs), COMM)
    assert s.n_tangents == 2 and s.buffer_rom.shape[0] == 3
    s.reset_pressure_at_receivers(len(rcv))
    s.compute_src_and_rcv_constants(sources_coords=[[20.0, 5.0]], receivers_coords=rcv, comm=COMM)
    for cycle in range(int(round(s.max_time / s.dt))):
        s.execute(timesample=cycle, comm=COMM)
    s.reset_wavefields()
    with np.load("phi/shot_0/reduced.npz") as z:
        N = z["M"].shape[0]
        assert z["Mp"].shape == (2, N, N) and z["Sp"].shape == (2, N, N)
    assert s.size_rom_frechet[1] > 0 and s.size_rom_frechet[2] > 0

    a = np.array([0.15, -0.12]) * THETA0
    s.order_frechet, s.order_gs = 0, -1
    _set_theta(s, np.full(IX * IY, THETA0) + a[0] * dirs[0] + a[1] * dirs[1])
    full = _forward(s, rcv)
    _set_theta(s, np.full(IX * IY, THETA0))
    full0 = _forward(s, rcv)

    s.solver_rom = True
    rel = lambda u, v: np.linalg.norm(u - v) / np.linalg.norm(v)
    errs = {}
    for name, alpha in (("both", a), ("first", np.array([a[0], 0.0])), ("none", np.zeros(2))):
        s.alpha = alpha
        s.set_reduced_model(COMM)
        errs[name] = rel(_forward(s, rcv), full)
    s.alpha = np.zeros(2)
    s.set_reduced_model(COMM)
    err0 = rel(_forward(s, rcv), full0)
    print("reduced-model errors:", err0, errs, "perturbation effect", rel(full0, full))
    # reduction error at the expansion point
    assert err0 < 3e-2
    # the reduced model follows a perturbation along both directions, and
    # it needs both tangents to do so
    assert errs["both"] < 0.2 * errs["none"], errs
    assert errs["both"] < 0.5 * errs["first"], errs


def test_shifted_reduced_scalar_and_vector():
    rng = np.random.default_rng(1)
    B, P = rng.standard_normal((4, 4)), rng.standard_normal((2, 4, 4))
    assert np.allclose(_MM_shift(B, P, [0.3, -2.0]), B + 0.3 * P[0] - 2.0 * P[1])
    assert np.allclose(_MM_shift(B, P[0], 0.7), B + 0.7 * P[0])


def _MM_shift(*a):
    from utilities2D.solvers.rom import shifted_reduced
    return shifted_reduced(*a)


# ------------------------------------------------------------ optimizer
def test_quadratic_fit_recovers_exact_quadratic():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 3)); H = A @ A.T + np.eye(3)
    g = rng.standard_normal(3)
    q = lambda u: 1.5 + g @ u + 0.5 * u @ H @ u
    U = composite_design(np.zeros(3), np.ones(3))
    assert U.shape == (10, 3)
    c, g2, H2 = quadratic_fit_nd(U, [q(u) for u in U])
    assert np.isclose(c, 1.5) and np.allclose(g2, g) and np.allclose(H2, H)


def test_pr_plus_beta():
    assert pr_plus_beta(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == 0.0
    assert np.isclose(pr_plus_beta(np.array([1.0, 1.0]), np.array([1.0, 0.0])), 1.0)


class _Quadratic:
    """J(x) = 1/2 (x - xs)^T A (x - xs), ill conditioned, with fake
    gradient / full-order / reduced evaluators in the FWI signatures."""

    def __init__(self, n=40, cond=200.0, seed=3):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        self.A = Q @ np.diag(np.geomspace(1.0, cond, n)) @ Q.T
        self.xs = rng.standard_normal(n)
        self.D = None
        self.n_full = 0

    def J(self, x):
        r = x - self.xs
        return 0.5 * r @ self.A @ r

    def jac(self, x, *args, compute_full_cf=False, basis_mode="none", frechet_order=0):
        g = self.A @ (x - self.xs)
        return (g, g, self.J(x)) if compute_full_cf else (g, g)

    def func_full(self, x, *args):
        self.n_full += 1
        return self.J(x)

    def build_basis(self, x, directions, *args):
        self.D = np.column_stack(directions)

    def func(self, x, *args, alpha=None):
        a = np.atleast_1d(np.asarray(alpha, dtype=float))
        return self.J(x + self.D[:, :a.size] @ a)


def _run(variant, prob, maxiter, tmp_path, n=None):
    opts = {"subspace": variant, "maxiter": maxiter, "alpha": 0.01, "taper_outward": False}
    if n is not None:
        opts["n_directions"] = n
    opt = SubspaceOptimizer(prob.func, jac=prob.jac, bounds=[[-1e6, 1e6]], options=opts,
                                func_full=prob.func_full, build_basis=prob.build_basis)
    return prob.J(opt.optimize(np.zeros(prob.xs.size)))


@pytest.mark.parametrize("variant,n", [("full", 1), ("full", 2), ("rom", 3), ("cg", None)])
def test_subspace_variants_converge(variant, n, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prob = _Quadratic()
    J0 = prob.J(np.zeros(prob.xs.size))
    Jsd = _run("full", _Quadratic(), 15, tmp_path, n=1)   # steepest descent, exact-ish steps
    J = _run(variant, prob, 15, tmp_path, n=n)
    assert J < J0
    if variant != "full" or n != 1:
        # memory directions: much faster than steepest descent
        assert J < 0.3 * Jsd
    assert os.path.exists("fwi_linesearch_metrics.txt")
