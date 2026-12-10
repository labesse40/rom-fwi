"""End-to-end checks of the FWI problem on a small synthetic case: adjoint
gradient against finite differences, full-order consistency of the two
solvers and accuracy of the MOR-TL reduced model along the descent
direction."""
import h5py
import numpy as np
import pytest

from utilities2D.cli.fwi import build_problem
from utilities2D.cli.modeling import run_modeling
from utilities2D.io.config import complete_config

NX, NZ, H = 30, 20, 10.0


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("fwi_case")
    X, Z = np.meshgrid((np.arange(NX) + .5) * H, (np.arange(NZ) + .5) * H)
    background = np.full((NZ, NX), 2000.0)
    anomaly = 200.0 * np.exp(-((X - 150) ** 2 + (Z - 120) ** 2) / (2 * 30.0 ** 2))
    for name, v in (("true.h5", background + anomaly), ("start.h5", background)):
        with h5py.File(root / name, "w") as f:
            f["velocity"] = v
    base = {"mesh": {"lx": NX * H, "ly": NZ * H, "nx": NX, "ny": NZ, "order": 2},
            "time": {"t_max": 0.25, "dt": 5e-4, "dt_seismo": 5e-4, "dt_wavefield": 5e-4},
            "source": {"frequency": 15.0},
            "acquisition": {"sources": [[150.03, 10.03]],
                            "receivers": {"start": [20.01, 15.01], "end": [280.01, 15.01], "count": 10}},
            "data": {"directory": str(root / "observed")}}
    run_modeling(complete_config(dict(base, model={"file": str(root / "true.h5")})))
    perturbation = np.exp(-((X - 150) ** 2 + (Z - 120) ** 2) / (2 * 40.0 ** 2)).ravel()
    return root, base, perturbation


def _problem(case, method, monkeypatch):
    root, base, _ = case
    monkeypatch.chdir(root)
    cfg = complete_config(dict(base, model={"file": str(root / "start.h5")},
                               inversion={"method": method, "velocity_bounds": [1000.0, 4000.0]}))
    problem, _ = build_problem(cfg)
    return problem


def test_gradient_matches_finite_differences(case, monkeypatch):
    problem = _problem(case, "classic", monkeypatch)
    x = problem.model.copy()
    grad = problem.gradient(x)[0]
    d = case[2] * x.mean() * 0.05
    eps = 0.1
    fd = (problem.cost(x + eps * d) - problem.cost(x - eps * d)) / (2 * eps)
    assert abs(fd - grad @ d) <= 0.03 * abs(fd)


def test_rom_solver_full_order_cost_matches_classic_solver(case, monkeypatch):
    classic = _problem(case, "classic", monkeypatch)
    rom = _problem(case, "rom", monkeypatch)
    x = classic.model + 0.02 * classic.model.mean() * case[2]
    assert rom.cost_full(x) == pytest.approx(classic.cost(x), rel=1e-12)


def test_reduced_cost_tracks_full_order_cost(case, monkeypatch):
    problem = _problem(case, "rom", monkeypatch)
    x = problem.model.copy()
    _, dir_j, j_rom0 = problem.gradient_rom(x, compute_full_cf=True, basis_mode="current")
    assert j_rom0 == pytest.approx(problem.last_true_cost(), rel=1e-2)
    # The solver scales the direction by its max-abs.
    d = -dir_j / np.max(np.abs(dir_j))
    for a in (0.02, 0.1):
        alpha = a * x.mean()
        j_rom = problem.cost_rom(x, alpha=alpha)
        j_full = problem.cost_full(np.clip(x + alpha * d, problem.low, problem.high))
        assert j_rom == pytest.approx(j_full, rel=0.05)


def test_direction_mask_weights_the_descent_direction(case, monkeypatch):
    root, base, _ = case
    problem = _problem(case, "classic", monkeypatch)
    _, dir_plain = problem.gradient(problem.model)
    mask = np.zeros((NZ, NX))
    mask[:, NX // 2:] = 0.5
    with h5py.File(root / "mask.h5", "w") as f:
        f["mask"] = mask
    cfg = complete_config(dict(base, model={"file": str(root / "start.h5")},
                               inversion={"method": "classic", "velocity_bounds": [1000.0, 4000.0],
                                          "direction_mask": str(root / "mask.h5")}))
    masked, _ = build_problem(cfg)
    _, dir_masked = masked.gradient(masked.model)
    assert np.array_equal(dir_masked, dir_plain * mask.ravel())


def test_depth_mute_uses_the_global_mesh():
    """The descent direction is global: the mute must not depend on the
    rank's subdomain (here a 2x2 decomposition of a 100 x 50 mesh)."""
    from types import SimpleNamespace
    from utilities2D.fwi import FWIProblem
    sub = SimpleNamespace(Ix=51, Iy=26, Ly=260.0, Ixg=100, Iyg=50)
    solver = SimpleNamespace(subdomain=sub, L=[1000.0, 500.0], set_model_parametrization=lambda p: None)
    problem = FWIProblem(solver, [], np.ones(5000), ".", min_depth=30.0, comm=__import__("mpi4py").MPI.COMM_SELF)
    d = problem._direction_from_gradient(np.ones(5000)).reshape(50, 100)
    assert not d[:3].any() and d[3:].all()  # 10 m cells: the three rows above 30 m
