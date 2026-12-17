"""Tests de compressibilite_wave_equation.py et erreur_mortl_distance.py sur un petit probleme (maillage 12 x 20,
degre 3, 12 sources).
pytest test_compressibilite_wave_equation.py
"""
import csv
from functools import lru_cache

import numpy as np
import pytest
import scipy.linalg as sla

import compressibilite_wave_equation as cw
import erreur_mortl_distance as em
from sem2d_depot import ricker

OPTIONS = ("--modele gradient_vertical --f0 4 --lengths 600 1000 --elements 12 20 --degree 3 --t-final 0.6 "
           "--n-snapshots 20 --n-sources 12 --n-train 4 --source-y 60 --source-width 15 --geometrie bande "
           "--y-separation 400 --n-demo 8 --n-svd 1 4 8 --eps-qr 1e-1 1e-3 --eps-mortl 1e-1 1e-3 "
           "--taille-lot 4").split()
SAND = ["--modele", "layers6_sand_block", "--geometrie", "bloc"]


@lru_cache
def _problem(*extra):
    return cw.build_problem(cw.parse_args([*OPTIONS, *extra]))


@lru_cache
def _candidates(order=2):
    """Snapshots d'entrainement de u et de ses derivees en x_s : liste de tableaux (ddl, n)."""
    p = _problem()
    return [cw.simulate_snapshots(p, cw.source_matrix(p, p.x_sources[p.train], k)).reshape(p.free.size, -1)
            for k in range(order + 1)]


@lru_cache
def _study(*extra):
    """(probleme, bases evaluees sur les sources de test, valeurs singulieres)."""
    a = cw.parse_args([*OPTIONS, *extra])
    p = cw.build_problem(a)
    bases, sigma = cw.build_bases(p, a, cw.training_snapshots(p, a)[0])
    cw.evaluate(p, bases, a.taille_lot)
    return p, bases, sigma


def _pod(p, iR, n):
    return cw.pod_svd(_candidates()[0][iR], p.w[iR])[0][:, :n]


def _trajectories(p, iF, iR, Phi, src):
    """Champs du SEM complet et du modele couple a tous les pas : (nsteps, ddl) chacun."""
    g = p.g[:, [src]]
    exact, model, ue, uh = cw.Leapfrog(p, g), cw.Hybrid(p, iF, iR, Phi, g), [], []
    for n in range(p.nsteps):
        exact.advance(n)
        model.advance(n)
        ue.append(exact.u[:, 0].copy())
        uh.append(model.field()[:, 0])
    return np.array(ue), np.array(uh)


def _relative_error(w, uh, ue):
    return np.sqrt(np.sum(w * (uh - ue) ** 2) / np.sum(w * ue ** 2))


def _gram_err(Phi, w):
    return np.linalg.norm(Phi.T @ (w[:, None] * Phi) - np.eye(Phi.shape[1]))


# ------------------------------------------------------------------ probleme
def test_time_grid_and_sources():
    p = _problem()
    assert p.dt <= p.solver.stable_dt(cw.SECURITE_CFL) * (1 + 1e-12) and abs(p.dt * p.nsteps - 0.6) < 1e-12
    assert abs(p.ft[7] - ricker(7 * p.dt, 4.0)) < 1e-15
    assert p.snap[0] >= 1 and p.snap[-1] == p.nsteps and np.all(np.diff(p.snap) > 0)
    assert set(p.train).isdisjoint(p.test) and p.train.size + p.test.size == 12
    x, y = p.mesh.coordinates[p.free].T
    ref = p.W * np.exp(-((x - p.x_sources[5]) ** 2 + (y - 60) ** 2) / (2 * 15 ** 2))
    assert np.allclose(p.g[:, 5], ref, rtol=1e-12, atol=0)


def test_region_is_aligned_with_elements():
    p = _problem()
    assert p.region == (0.0, 600.0, 400.0)
    p = _problem(*SAND, "--f0", "8")                       # sable [200, 400] x [0, 200] agrandi de lambda / 2 = 75 m
    assert np.isclose(p.lam, 150.0) and np.allclose(p.region, (100.0, 500.0, 300.0))
    assert p.x_sources.min() >= 200 and p.x_sources.max() <= 400
    assert p.idx_F.size + p.idx_R.size == p.free.size
    h = 50 / 3                                             # nombre de noeuds de la region (surface exclue)
    assert p.idx_F.size == round(400 / h + 1) * round(300 / h)


def test_invalid_configurations_are_refused():
    for extra in (["--y-separation", "70"],                                     # region trop pres des sources
                  [*SAND, "--bloc", "250", "350", "100"],                       # region ne contenant pas les sources
                  ["--geometrie", "bloc"],                                      # ni bloc de sable ni --bloc
                  ["--ordre-mortl", "0"], ["--eps-qr", "1e-1", "1e-7"]):
        with pytest.raises(SystemExit):
            _problem(*extra)


def test_taylor_sources_match_finite_differences():
    """d^k g / dx_s^k et d u / dx_s : differences finies centrees, ecart en O(h^2)."""
    p = _problem()
    xs = p.x_sources[[3]]
    errs = []
    for h in (1.0, 0.5):
        gm, g0, gp = (cw.source_matrix(p, xs + d) for d in (-h, 0, h))
        errs.append([np.linalg.norm(cw.source_matrix(p, xs, k) - fd) / np.linalg.norm(fd)
                     for k, fd in ((1, (gp - gm) / (2 * h)), (2, (gp - 2 * g0 + gm) / h ** 2))])
    errs = np.array(errs)
    assert errs.max() < 2e-3 and np.all(np.abs(errs[0] / errs[1] - 4) < 0.1)
    fd = (cw.simulate_snapshots(p, gp) - cw.simulate_snapshots(p, gm)) / (2 * h)
    tangent = cw.simulate_snapshots(p, cw.source_matrix(p, xs, 1))
    assert np.linalg.norm(tangent - fd) < 1e-3 * np.linalg.norm(fd)


# ------------------------------------------------------------------ schemas en temps
def test_leapfrog_matches_naive_formula():
    """Noyaux numba (lot et source seule) : identiques a la formule ecrite directement avec numpy."""
    p = _problem()
    g = p.g[:, [0, 3, 7]]
    m, s, dt = p.m[:, None], p.s[:, None], p.dt
    u, prev = np.zeros_like(g), 0.5 * dt ** 2 * p.ft[0] * g / m
    batch, single = cw.Leapfrog(p, g), cw.Leapfrog(p, g[:, [1]])
    for n in range(p.nsteps):
        rhs = 2 * m * u - dt ** 2 * (p.R @ u) - (m - 0.5 * dt * s) * prev + dt ** 2 * p.ft[n] * g
        u, prev = rhs / (m + 0.5 * dt * s), u
        batch.advance(n)
        single.advance(n)
    assert np.abs(u).max() > 1e-8
    assert np.abs(batch.u - u).max() < 1e-12 * np.abs(u).max()
    assert np.abs(single.u[:, 0] - u[:, 1]).max() < 1e-12 * np.abs(u).max()


def test_leapfrog_matches_repo_solver():
    """Meme solution que AcousticSolver2D (champs en float32 : tolerance 1e-6)."""
    p = _problem()
    for k in (1, 6):
        def source(x, y, t):
            return np.exp(-((x - p.x_sources[k]) ** 2 + (y - 60) ** 2) / (2 * 15 ** 2)) * ricker(t, 4.0)

        *_, ref = p.solver.simulate(np.zeros(p.mesh.ndof), p.dt, p.nsteps // 2, source=source)
        u = cw.simulate_snapshots(p, p.g[:, [k]], steps=np.array([p.nsteps // 2]))[:, 0, 0]
        assert np.linalg.norm(u - ref[p.free]) < 1e-6 * np.linalg.norm(ref)


def test_hybrid_equals_dense_galerkin():
    """Region bande, region bloc, POD seul : le modele couple coincide, a tous les pas, avec le Galerkin global ecrit
    avec des matrices pleines sur la base B = diag(I_F, Phi)."""
    p = _problem()
    x, y = p.mesh.coordinates[p.free].T
    block = (x >= 150 - 1e-6) & (x <= 450 + 1e-6) & (y <= 300 + 1e-6)
    src, dt = p.test[2], p.dt
    for iF, iR in (*p.configs.values(), (np.flatnonzero(block), np.flatnonzero(~block))):
        Phi = _pod(p, iR, 6)
        B = np.zeros((p.free.size, iF.size + 6))
        B[iF, np.arange(iF.size)] = 1.0
        B[iR, iF.size:] = Phi
        M, S, K = B.T @ (p.m[:, None] * B), B.T @ (p.s[:, None] * B), B.T @ (p.R @ B)
        b = B.T @ p.g[:, src]
        lu = sla.lu_factor(M + 0.5 * dt * S)
        q, prev, ud = np.zeros_like(b), 0.5 * dt ** 2 * p.ft[0] * np.linalg.solve(M, b), []
        for n in range(p.nsteps):
            rhs = 2 * M @ q - dt ** 2 * (K @ q) - (M - 0.5 * dt * S) @ prev + dt ** 2 * p.ft[n] * b
            q, prev = sla.lu_solve(lu, rhs), q
            ud.append(B @ q)
        ud, uh = np.array(ud), _trajectories(p, iF, iR, Phi, src)[1]
        assert np.abs(ud).max() > 1e-6 and np.abs(uh - ud).max() < 1e-10 * np.abs(ud).max()


def test_hybrid_is_exact_if_the_trajectory_is_in_the_basis():
    p = _problem()
    iF, iR = p.idx_F, p.idx_R
    src = p.test[2]
    trajectory = cw.simulate_snapshots(p, p.g[:, [src]], steps=np.arange(1, p.nsteps + 1))[:, 0]
    Phi, sigma = cw.pod_svd(trajectory[iR], p.w[iR])
    keep = np.sum(sigma > 1e-13 * sigma[0])
    assert keep < iR.size
    ue, uh = _trajectories(p, iF, iR, Phi[:, :keep], src)
    assert _relative_error(p.w, uh, ue) < 1e-9


# ------------------------------------------------------------------ bases
def test_pod_is_optimal():
    """Eckart-Young, pour les deux produits scalaires."""
    p = _problem()
    S = _candidates()[0][p.idx_R]
    for w in (p.W[p.idx_R], p.m[p.idx_R]):
        Phi, sigma = cw.pod_svd(S, w)
        assert _gram_err(Phi, w) < 1e-12
        for n in (3, 10):
            res = S - Phi[:, :n] @ (Phi[:, :n].T @ (w[:, None] * S))
            err2 = np.sum(w[:, None] * res ** 2) / np.sum(w[:, None] * S ** 2)
            assert abs(err2 - cw.residual_energy(sigma)[n - 1]) < 1e-12


def test_rsvd_matches_numpy_reference():
    """Meme sous-espace que l'algorithme de Halko et al. ecrit avec numpy, a matrice aleatoire egale."""
    p = _problem()
    w = p.w[p.idx_R]
    S = _candidates()[0][p.idx_R]
    sq = np.sqrt(w)[:, None]
    for n, oversampling, power_iter, seed in ((4, 10, 2, 3), (16, 5, 1, 0), (8, 3, 0, 7)):
        Phi, sigma = cw.pod_rsvd(S, w, n, oversampling, power_iter, seed)
        A, Q = sq * S, np.random.RandomState(seed).normal(size=(S.shape[1], n + oversampling))
        for _ in range(power_iter):
            Q = np.linalg.qr(A.T @ np.linalg.qr(A @ Q)[0])[0]
        Q = np.linalg.qr(A @ Q)[0]
        u, sigma_ref, _ = np.linalg.svd(Q.T @ A, full_matrices=False)
        ref = (Q @ u[:, :n]) / sq
        assert np.allclose(sigma, sigma_ref[:n], rtol=1e-9) and _gram_err(Phi, w) < 1e-12
        gap = Phi @ (Phi.T @ (w[:, None] * S)) - ref @ (ref.T @ (w[:, None] * S))
        assert np.abs(gap).max() < 1e-8 * np.abs(S).max()


def test_qr_mor_matches_naive_truncated_qr():
    """QR-MOR (Gram-Schmidt du depot, float32, par paquets) : memes vecteurs gardes et meme sous-espace qu'un QR tronque
    en norme R ecrit snapshot par snapshot en float64."""
    p = _problem()
    iR = p.idx_R
    S, K, w = _candidates()[0], p.R[iR][:, iR], p.w[iR]
    for eps, tol in ((1e-1, 1e-5), (1e-3, 1e-4)):
        Q = np.zeros((iR.size, 0))
        for v in S[iR].T:
            q = v - Q @ (Q.T @ (K @ v))
            q -= Q @ (Q.T @ (K @ q))
            if q @ (K @ q) > eps * (v @ (K @ v)):
                Q = np.column_stack([Q, q / np.sqrt(q @ (K @ q))])
        Phi = cw.depot_basis(p, [S], iR, eps)
        assert Phi.shape == Q.shape and _gram_err(Phi, w) < 1e-10
        res = Phi - Q @ (Q.T @ (K @ Phi))
        assert np.sqrt(np.sum(res * (K @ res), 0) / np.sum(Phi * (K @ Phi), 0)).max() < tol


def test_depot_basis_respects_epsilon():
    """QR-MOR et MOR-TL : chaque candidat v verifie ||v - P v||_R^2 <= eps ||v||_R^2, et N croit quand eps diminue."""
    p = _problem()
    iR = p.idx_R
    K = p.R[iR][:, iR]
    for candidates in (_candidates()[:1], _candidates()[:2], _candidates()):
        C, sizes = np.hstack(candidates)[iR], []
        for eps in (1e-1, 1e-3, 1e-4, 1e-6):
            Phi = cw.depot_basis(p, candidates, iR, eps)
            res = C - Phi @ np.linalg.solve(Phi.T @ (K @ Phi), Phi.T @ (K @ C))
            ratio = np.sum(res * (K @ res), 0) / np.sum(C * (K @ C), 0)
            assert ratio.max() <= eps * (1 + 1e-6) and _gram_err(Phi, p.w[iR]) < 1e-10
            sizes.append(Phi.shape[1])
        assert sizes[0] < sizes[1] < sizes[2] < sizes[3] <= C.shape[1]


# ------------------------------------------------------------------ etude
@pytest.mark.parametrize("extra", [(), ("--produit-scalaire", "M")])
def test_errors_match_direct_computation(extra):
    """Erreurs calculees "au vol" = calcul direct sur les trajectoires ; independantes de la taille des lots."""
    p, bases, _ = _study(*extra)
    again = [dict(b) for b in bases]
    cw.evaluate(p, again, 3)
    for b, b2 in zip(bases, again):
        for key in ("erreur", "projection"):
            assert np.allclose(b[key], b2[key], rtol=1e-8)
    for b in bases[::3]:
        iF, iR = p.configs[b["config"]]
        ue, uh = (u[p.snap - 1] for u in _trajectories(p, iF, iR, b["Phi"], p.test[3]))
        w = p.w[iR]
        projection = (ue[:, iR] * w) @ b["Phi"] @ b["Phi"].T
        assert np.isclose(b["erreur"][3], _relative_error(p.w, uh, ue), rtol=1e-8)
        assert np.isclose(b["projection"][3], _relative_error(w, projection, ue[:, iR]), rtol=1e-8)


def test_study_properties():
    p, bases, sigma = _study()
    assert len(bases) == 2 * (3 + 2 + 3 + 2)
    for b in bases:
        family = cw.family_of(bases, b["config"], b["methode"])
        assert family[-1]["erreur"].max() < family[0]["erreur"].max()                 # l'erreur baisse avec N
        N = min(b["N"], sigma[b["config"]].size)
        optimum = cw.residual_energy(sigma[b["config"]])[N - 1]
        assert b["erreur_entrainement"] ** 2 >= optimum - 1e-12                        # jamais mieux que la POD
        if b["methode"] == "svd":
            assert abs(b["erreur_entrainement"] ** 2 - optimum) < 1e-12
        if b["config"] == "POD_seul":
            assert np.all(b["erreur"] >= b["projection"] * (1 - 1e-9))
    for svd, rsvd in zip(*(cw.family_of(bases, "POD_seul", m) for m in ("svd", "rsvd"))):
        assert svd["N"] == rsvd["N"] and rsvd["erreur"].max() < 1.2 * svd["erreur"].max()
    region, alone = (cw.family_of(bases, config, "svd")[1] for config in p.configs)
    assert region["erreur"].max() < alone["erreur"].max()                              # la region SEM aide


def test_pick_basis():
    errors = {2: 1e-1, 5: 8e-4, 9: 2e-4, 14: 5e-4}
    family = [dict(N=n, erreur=np.array([e, e / 2])) for n, e in errors.items()]
    assert cw.pick_basis(family, 1e-3)["N"] == 5
    assert cw.pick_basis(family, 1e-5)["N"] == 9  # cible non atteinte : la plus precise


@pytest.mark.parametrize("method", cw.METHODES)
def test_smallest_basis(method, monkeypatch):
    """La base trouvee atteint la tolerance sur toutes les sources de test, avec moins de modes que la grille."""
    monkeypatch.setattr(cw, "PRECISION_N", 1)
    p, bases, _ = _study()
    candidates = cw.training_snapshots(p, cw.parse_args(OPTIONS))[0]
    config = "POD_seul"
    iR, family = p.configs[config][1], cw.family_of(bases, config, method)
    low, high = family[-2:]
    tol = np.sqrt(low["erreur"].max() * high["erreur"].max())
    best = cw.smallest_basis(p, family, iR, candidates, tol, 4)
    assert low["N"] < best["N"] < high["N"] and best["erreur"].size == p.test.size and best["erreur"].max() <= tol
    if method == "svd":                                        # un mode de moins ne suffit pas
        shorter = dict(best, Phi=np.ascontiguousarray(high["Phi"][:, :best["N"] - 1]))
        cw.evaluate(p, [shorter], 4)
        assert shorter["erreur"].max() > tol
    assert cw.smallest_basis(p, family, iR, candidates, 1e-12, 4) is cw.pick_basis(family, 1e-12)


def test_same_size_bases():
    """Toutes les methodes ont une base de la taille demandee ; hors d'atteinte : la plus proche."""
    a = cw.parse_args([*OPTIONS, "--n-demo", "15"])
    p = cw.build_problem(a)
    candidates = cw.training_snapshots(p, a)[0]
    bases = cw.same_size_bases(p, a, candidates)
    assert [(b["config"], b["methode"]) for b in bases] == [(c, m) for c in p.configs for m in cw.METHODES]
    for b in bases:
        assert b["N"] == b["Phi"].shape[1] == 15 and _gram_err(b["Phi"], p.w[p.configs[b["config"]][1]]) < 1e-9
        if b["eps"] is not None:                               # le seuil annonce redonne bien la base
            again = cw.build_single(p, b["methode"], p.configs[b["config"]][1], candidates, b["eps"])
            assert np.array_equal(again, b["Phi"])
    eps, Phi = cw.basis_of_size(p, "qr", p.idx_R, candidates, 10 ** 6)
    assert eps == cw.EPS_MIN_DEPOT and Phi.shape[1] > 15


def test_worst_source_simulation():
    p, bases, _ = _study()
    b = cw.family_of(bases, "region_SEM+reduit", "svd")[1]
    demo = cw.simulate_worst_source(p, b, np.array([3, p.nsteps]))
    at_snapshots = np.sqrt(demo.err2[p.snap - 1].sum() / demo.ref2[p.snap - 1].sum())
    assert np.isclose(at_snapshots, b["erreur"].max(), rtol=1e-9)
    u, v = demo.frames[-1]
    assert len(demo.frames) == 2 and np.isclose(p.w @ (v - u) ** 2, demo.err2[-1])


def test_full_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "GIF_FRAMES", 4)
    monkeypatch.setattr(cw, "REPETITIONS_TEMPS", 1)
    cw.run_logged(cw.run, cw.parse_args([*OPTIONS, "--output", str(tmp_path)]))
    for name in ("compressibilite", "energie_cumulee", "erreur_position_source", "erreur_temps"):
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
    for method in cw.METHODES:
        for scale in ("lineaire", "log"):
            assert (tmp_path / f"propagation_{method}_{scale}.gif").stat().st_size > 1000
    with open(tmp_path / "resultats.csv") as f:
        rows = list(csv.DictReader(f))
    _, bases, _ = _study()
    assert np.allclose([float(r["erreur_pire_cas"]) for r in rows], [b["erreur"].max() for b in bases], rtol=1e-5)
    with open(tmp_path / "temps.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and all(float(r["sem_complet_ms"]) > 0 for r in rows)
    assert "=== Temps, plus petit N" in (tmp_path / "execution.log").read_text()


# ------------------------------------------------------------------ erreur_mortl_distance.py
def test_single_source_mortl(tmp_path, monkeypatch):
    """Une seule source d'entrainement : erreur en O(d^(L + 1)) a l'ordre L (QR-MOR : L = 0), presque nulle en 0."""
    monkeypatch.setattr(em, "DISTANCE_MIN", 2.0)
    monkeypatch.setattr(em, "N_TEST", 6)
    a = em.parse_args([*OPTIONS, "--n-snapshots", "60", "--x0", "450", "--eps", "1e-6", "--ordres", "2", "0", "1",
                       "--distance-max", "1000", "--output", str(tmp_path)])
    cw.run_logged(em.run, a)
    assert (tmp_path / "erreur_mortl_distance.png").stat().st_size > 0
    with open(tmp_path / "resultats.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 3 * 7
    for order, method in enumerate(("QR-MOR", "MOR-TL ordre 1", "MOR-TL ordre 2")):
        mine = [r for r in rows if r["methode"] == method and r["configuration"] == "POD_seul"]
        d, e = (np.array([float(r[key]) for r in mine]) for key in ("distance_m", "erreur"))
        assert d[0] == 0 and np.isclose(d[-1], 390) and np.all(np.diff(e[:5]) > 0)             # x_s de 60 a 540 m
        slope = np.log(e[3] / e[2]) / np.log(d[3] / d[2])              # points au-dessus du plancher e[0]
        assert abs(slope - order - 1) < 0.2 and e[0] < 1e-4
    a.distance_max = 30.0
    assert np.isclose(em.single_source_problem(a)[1][-1], 30)
    for bad in (["--eps", "1e-7"], ["--ordres", "-1"], ["--x0", "10"]):
        with pytest.raises(SystemExit):
            em.single_source_problem(em.parse_args([*OPTIONS, *bad]))
