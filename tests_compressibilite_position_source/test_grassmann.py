"""Tests de grassmann.py (donnees synthetiques), puis de grassmann_wave_equation.py, erreur_frequence.py et
erreur_distance_sources.py (donnees synthetiques et petit probleme de test_compressibilite_wave_equation.py).
pytest test_grassmann.py
"""
import csv

import numpy as np
import pytest
import scipy.linalg as sla

import compressibilite_wave_equation as cw
import erreur_distance_sources as ed
import erreur_frequence as ef
import grassmann as gr
import grassmann_wave_equation as gw
from sem2d_depot import simulate_snapshots, source_matrix
from test_compressibilite_wave_equation import OPTIONS, _problem

N_X, N = 300, 8
DENSE = ("--n-sources", "33", "--n-train", "17")        # sources assez proches pour interpoler les bases


def _weights(rng):
    return rng.uniform(0.3, 3.0, N_X)                 # poids diagonaux, comme la masse GLL


def _pair(rng, w, scale=0.4):
    P0 = gr.orthonormalize(rng.standard_normal((N_X, N)), w)
    return P0, gr.orthonormalize(P0 + scale * rng.standard_normal((N_X, N)), w)


def _random_orthogonal(rng):
    return np.linalg.qr(rng.standard_normal((N, N)))[0]


def _norm(Psi, w):
    return np.linalg.norm(np.sqrt(w)[:, None] * Psi)


def _gram_err(P, w):
    return np.linalg.norm(P.T @ (w[:, None] * P) - np.eye(P.shape[1]))


def _distance(P0, P1, w):
    """Distance de Grassmann (norme 2 des angles principaux)."""
    return np.linalg.norm(gr.principal_angles(P0, P1, w))


def _gap(P0, P1, w):
    """Ecart entre deux sous-espaces, precis pres de 0 : ||sin(beta)||_2."""
    return np.linalg.norm(np.sin(gr.principal_angles(P0, P1, w)))


def _smooth_family(rng, w):
    """Courbe reguliere de sous-espaces, qui n'est pas une geodesique."""
    A, B, C = (rng.standard_normal((N_X, N)) for _ in range(3))
    return lambda mu: gr.orthonormalize(A + np.sin(2 * mu) * B + 0.5 * np.cos(3 * mu) * C, w)


# ---------------------------------------------------------------- grassmann.py
def test_orthonormalize_and_angles_match_scipy():
    rng = np.random.default_rng(1)
    w = _weights(rng)
    P0, P1 = _pair(rng, w)
    assert _gram_err(P0, w) < 1e-13 and _gram_err(P1, w) < 1e-13
    sq = np.sqrt(w)[:, None]
    ang = gr.principal_angles(P0, P1, w)
    assert np.all(np.diff(ang) >= -1e-15)
    assert np.allclose(ang, np.sort(sla.subspace_angles(sq * P0, sq * P1)), rtol=0, atol=1e-12)
    # symetrie, independance vis-a-vis de la base choisie
    H0, H1 = _random_orthogonal(rng), _random_orthogonal(rng)
    assert np.allclose(gr.principal_angles(P1, P0, w), ang, rtol=0, atol=1e-12)
    assert np.allclose(gr.principal_angles(P0 @ H0, P1 @ H1, w), ang, rtol=0, atol=1e-12)
    assert _gap(P0, P0 @ H0, w) < 1e-13


def test_log_is_tangent_and_matches_handwritten_formula():
    rng = np.random.default_rng(3)
    w = _weights(rng)
    P0, P1 = _pair(rng, w)
    sq = np.sqrt(w)[:, None]
    Psi, beta = gr.grassmann_log(P0, P1, w)
    assert np.linalg.norm(P0.T @ (w[:, None] * Psi)) < 1e-13
    # formule avec inverse (cours, eq. (logsvd)), en cadre euclidien
    A, B = sq * P0, sq * P1
    u, g, vt = np.linalg.svd((B - A @ (A.T @ B)) @ np.linalg.inv(A.T @ B), full_matrices=False)
    assert np.linalg.norm(sq * Psi - (u * np.arctan(g)) @ vt) < 1e-12
    assert abs(_norm(Psi, w) - _distance(P0, P1, w)) < 1e-12
    assert abs(beta - gr.principal_angles(P0, P1, w)[-1]) < 1e-12


def test_exp_log_are_inverse():
    rng = np.random.default_rng(4)
    w = _weights(rng)
    P0, P1 = _pair(rng, w)
    Y = gr.grassmann_exp(P0, gr.grassmann_log(P0, P1, w)[0], w)
    assert _gram_err(Y, w) < 1e-13
    assert _gap(Y, P1, w) < 1e-12
    assert _gap(gr.grassmann_exp(P0, np.zeros_like(P0), w), P0, w) < 1e-13
    # Log(Exp(Psi)) = Psi tant que ||Psi||_2 < pi/2, refus au-dela
    T = rng.standard_normal((N_X, N))
    T -= P0 @ (P0.T @ (w[:, None] * T))
    T /= np.linalg.norm(np.sqrt(w)[:, None] * T, 2)
    for scale in (1e-3, 0.5, 1.4):
        back, _ = gr.grassmann_log(P0, gr.grassmann_exp(P0, scale * T, w), w)
        assert _norm(back - scale * T, w) < 1e-10 / np.cos(scale), scale
    with pytest.raises(gr.GrassmannDomainError):
        gr.grassmann_exp(P0, 1.6 * T, w)


def test_result_does_not_depend_on_the_chosen_bases():
    """Les bases POD ont des signes arbitraires : changer de base dans un sous-espace ne change pas l'interpolation."""
    rng = np.random.default_rng(5)
    w = _weights(rng)
    P0, P1 = _pair(rng, w)
    H = _random_orthogonal(rng)
    Psi, _ = gr.grassmann_log(P0, P1, w)
    assert _norm(gr.grassmann_log(P0, P1 @ H, w)[0] - Psi, w) < 1e-12
    assert _norm(gr.grassmann_log(P0 @ H, P1, w)[0] - Psi @ H, w) < 1e-12
    assert _gap(gr.grassmann_exp(P0, 0.3 * Psi, w), gr.grassmann_exp(P0 @ H, 0.3 * Psi @ H, w), w) < 1e-12


def test_two_nodes_give_the_geodesic_from_either_reference():
    rng = np.random.default_rng(6)
    w = _weights(rng)
    P0, P1 = _pair(rng, w, scale=0.03)                         # assez proches pour la marge de l'interpolateur
    d = _distance(P0, P1, w)
    for a in (0.0, 0.25, 0.5, 1.0):
        A = gr.grassmann_exp(P0, a * gr.grassmann_log(P0, P1, w)[0], w)
        B = gr.grassmann_exp(P1, (1 - a) * gr.grassmann_log(P1, P0, w)[0], w)
        assert _gap(A, B, w) < 1e-12, a
        assert abs(_distance(P0, A, w) - a * d) < 1e-7 * max(d, 1.0), a
        assert _gap(gr.GrassmannInterpolator([0.0, 1.0], [P0, P1], w)(a), A, w) < 1e-12, a


def test_margin_rejects_nearly_orthogonal_subspaces():
    rng = np.random.default_rng(8)
    w = _weights(rng)
    P0 = gr.orthonormalize(rng.standard_normal((N_X, N)), w)
    q = rng.standard_normal((N_X, 1))
    q -= P0 @ (P0.T @ (w[:, None] * q))                        # orthogonal a span(P0)
    P1 = gr.orthonormalize(np.column_stack([P0[:, :-1], q]), w)
    assert abs(gr.principal_angles(P0, P1, w)[-1] - np.pi / 2) < 1e-12
    with pytest.raises(gr.GrassmannDomainError):
        gr.GrassmannInterpolator([0.0, 1.0], [P0, P1], w)(0.4)


def test_interpolator_nodes():
    rng = np.random.default_rng(9)
    w = _weights(rng)
    fam = _smooth_family(rng, w)
    mu = np.array([0.0, 0.2, 0.45, 0.6, 1.0])
    bases = [fam(m) for m in mu]
    for n_nodes in (2, 3, 4):
        interp = gr.GrassmannInterpolator(mu, bases, w, n_nodes=n_nodes)
        for m, Phi in zip(mu, bases):                          # exact aux noeuds
            assert _gap(interp(m), Phi, w) < 1e-12, (n_nodes, m)
        for x in (0.1, 0.5, 0.95, -0.05, 1.05):
            idx, ref = interp.nodes_for(x)
            assert idx.size == n_nodes and np.all(np.diff(idx) == 1)
            assert ref == np.argmin(np.abs(mu - x))
            if 0.0 <= x <= 1.0:                                # l'intervalle qui contient x est retenu
                k = np.searchsorted(mu, x)
                assert {k - 1, k} <= set(idx.tolist())
        assert _gram_err(interp(0.5), w) < 1e-13
    with pytest.raises(ValueError):
        gr.GrassmannInterpolator(mu, bases[:-1] + [bases[-1][:, :-1]], w)
    with pytest.raises(ValueError):
        gr.GrassmannInterpolator(mu[::-1], bases, w)


def test_interpolator_converges_at_lagrange_order():
    """Erreur au pire cas en O(h^2) pour 2 noeuds, O(h^3) pour 3 noeuds."""
    rng = np.random.default_rng(10)
    w = _weights(rng)
    fam = _smooth_family(rng, w)
    for order in (2, 3):
        errs = []
        for n in (8, 16, 32):
            mu = np.linspace(0.0, 1.0, n + 1)
            interp = gr.GrassmannInterpolator(mu, [fam(m) for m in mu], w, n_nodes=order)
            errs.append(max(_distance(interp(x), fam(x), w) for x in np.linspace(0.2, 0.8, 41)))
        rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
        assert np.all(rates > order - 0.3), (order, errs, rates)


def test_compact_interpolator_gives_the_same_basis():
    """Interpoler dans l'espace des bases voisines est exact : meme base, colonne par colonne."""
    rng = np.random.default_rng(11)
    w = _weights(rng)
    fam = _smooth_family(rng, w)
    mu = np.array([0.0, 0.2, 0.45, 0.6, 1.0])
    bases = [fam(m) for m in mu]
    for n_nodes in (2, 3, 4):
        full = gr.GrassmannInterpolator(mu, bases, w, n_nodes=n_nodes)
        compact = gr.CompactGrassmannInterpolator(mu, bases, w, n_nodes=n_nodes)
        for x in (*mu, 0.1, 0.3, 0.5, 0.55, 0.95, -0.05, 1.05):
            Y, block = compact.coordinates(x)
            assert Y.shape == (n_nodes * N, N) and _gram_err(Y, np.ones(len(Y))) < 1e-13
            assert _gram_err(block.Q, w) < 1e-13
            assert _norm(compact(x) - full(x), w) < 1e-11, (n_nodes, x)


def test_compact_interpolator_with_redundant_bases():
    """Bases voisines presque ou tout a fait identiques : leur reunion est de rang < n_nodes N."""
    rng = np.random.default_rng(12)
    w = _weights(rng)
    P0, _ = _pair(rng, w)
    P1 = gr.orthonormalize(P0 + 1e-9 * rng.standard_normal((N_X, N)), w)
    compact = gr.CompactGrassmannInterpolator([0.0, 0.5, 1.0], [P0, P0, P1], w, n_nodes=3)
    for x in (0.2, 0.7):
        assert _gram_err(compact(x), w) < 1e-13
        assert _gap(compact(x), P0, w) < 1e-6


def test_compact_interpolator_precomputes_reduced_operators():
    """Operateurs reduits obtenus sans revenir aux ddl ; apres prepare(), plus aucun precalcul en ligne."""
    rng = np.random.default_rng(13)
    w = _weights(rng)
    fam = _smooth_family(rng, w)
    mu = np.linspace(0.0, 1.0, 6)
    A, g = rng.standard_normal((N_X, N_X)), rng.standard_normal(N_X)
    calls = []

    def precompute(Q):
        calls.append(Q.shape)
        return Q.T @ (A @ Q), Q.T @ g

    interp = gr.CompactGrassmannInterpolator(mu, [fam(m) for m in mu], w, n_nodes=3, precompute=precompute)
    interp.prepare()
    assert calls == [(N_X, 3 * N)] * 4                         # un bloc par groupe de 3 noeuds consecutifs
    for x in np.linspace(0.0, 1.0, 23):
        Y, block = interp.coordinates(x)
        Phi, (Aq, gq) = interp(x), block.data
        assert np.allclose(Y.T @ Aq @ Y, Phi.T @ A @ Phi, rtol=0, atol=1e-11), x
        assert np.allclose(Y.T @ gq, Phi.T @ g, rtol=0, atol=1e-11), x
    assert len(calls) == 4


def test_compact_interpolator_refuses_the_same_points():
    rng = np.random.default_rng(14)
    w = _weights(rng)
    P0 = gr.orthonormalize(rng.standard_normal((N_X, N)), w)
    P1 = gr.orthonormalize(rng.standard_normal((N_X, N)), w)   # sous-espaces sans rapport : angles proches de pi/2
    bases = [P0, P0, P1]
    for cls in (gr.GrassmannInterpolator, gr.CompactGrassmannInterpolator):
        interp = cls([0.0, 0.5, 1.0], bases, w)
        assert _gap(interp(0.25), P0, w) < 1e-12
        with pytest.raises(gr.GrassmannDomainError):
            interp(0.75)
    interp.prepare()  # prepare() ne refuse rien, seul l'appel en x refuse


def test_fallback_to_two_nodes():
    """Interpolation a 4 noeuds refusee : repli sur les 2 noeuds qui encadrent x, sans toucher aux autres x."""
    rng = np.random.default_rng(15)
    w = _weights(rng)
    fam = _smooth_family(rng, w)
    mu = np.linspace(0.0, 0.35, 8)
    bases = [fam(m) for m in mu[:-1]] + [gr.orthonormalize(rng.standard_normal((N_X, N)), w)]   # derniere base eloignee
    two = gr.GrassmannInterpolator(mu, bases, w, n_nodes=2)
    four = gr.GrassmannInterpolator(mu, bases, w, n_nodes=4)
    far, near = 0.28, 0.08
    with pytest.raises(gr.GrassmannDomainError):
        four(far)
    for cls in (gr.GrassmannInterpolator, gr.CompactGrassmannInterpolator):
        interp = cls(mu, bases, w, n_nodes=4, fallback=True)
        assert _gap(interp(far), two(far), w) < 1e-11
        assert _gap(interp(near), four(near), w) < 1e-11
        assert interp.fallbacks == {far}
        with pytest.raises(gr.GrassmannDomainError):           # les 2 noeuds sont refuses aussi
            interp(0.34)


# --------------------------------------------------- grassmann_wave_equation.py
def _projection_errors(Phi, S, w, sizes):
    """Erreur de projection de S (ddl, instant) sur les N premiers modes de Phi, calculee par gw.captured_errors."""
    WS = w[:, None] * S
    return gw.captured_errors(Phi.T @ WS, np.sum(WS * S), sizes)


def test_projection_errors_match_residual_and_eckart_young():
    rng = np.random.default_rng(1)
    w = _weights(rng)
    S = rng.standard_normal((N_X, 25)) * 0.8 ** np.arange(25)
    Phi, sigma = cw.pod_svd(S, w)
    sizes = [1, 5, 10, 20, 24]
    err = _projection_errors(Phi, S, w, sizes)
    residual = [_norm(S - Phi[:, :n] @ (Phi[:, :n].T @ (w[:, None] * S)), w) / _norm(S, w) for n in sizes]
    assert np.allclose(err, residual, rtol=1e-6, atol=1e-10)
    assert np.allclose(err, np.sqrt(cw.residual_energy(sigma)[np.array(sizes) - 1]), rtol=1e-6, atol=1e-10)
    assert np.isnan(_projection_errors(Phi[:, :10], S, w, [20])[0])            # N > nombre de modes


def test_group_singular_values_give_the_neglected_energy():
    """energie_cumulee.png : 1 - E(N), calculee avec les sigma_i d'un groupe, est l'erreur de projection^2 de ses
    snapshots."""
    rng = np.random.default_rng(2)
    w = _weights(rng)
    S = rng.standard_normal((N_X, 4, 10)) * 0.7 ** np.arange(10)
    bases, sigmas = gw.build_bases(S, w)
    local, pairs, glob = bases
    assert [len(sigmas[m]) for m in ("locale", "paire", "globale")] == [4, 3, 1]
    for Phi, sigma, group in ((local[2], sigmas["locale"][2], S[:, 2]),
                              (pairs[1], sigmas["paire"][1], S[:, 1:3].reshape(N_X, -1)),
                              (glob, sigmas["globale"][0], S.reshape(N_X, -1))):
        assert np.allclose(_projection_errors(Phi, group, w, [1, 4, 8]) ** 2, cw.residual_energy(sigma)[[0, 3, 7]])


def test_summarize():
    stats = gw.summarize({"m": np.array([[1.0, 3.0, 2.0], [np.nan] * 3])})["m"]      # 2e ligne : base inexistante
    assert np.allclose(stats, [[3.0, 2.0], [np.nan, np.nan]], equal_nan=True)


def test_errors_of_a_smooth_family():
    """Etude complete sur une famille analytique de champs : `propre` est la borne inferieure, et l'interpolation bat
    la base du plus proche voisin."""
    xi, t = np.linspace(0.0, 1.0, N_X), np.linspace(0.0, 1.0, 100)
    x_sources = np.linspace(0.45, 0.55, 41)
    train = np.arange(0, 41, 5)
    test = np.setdiff1d(np.arange(41), train)

    def snapshots(sources):
        return np.stack([np.exp(-(((xi[:, None] - x) ** 2 - t ** 2 / 4) / 0.05) ** 2) for x in x_sources[sources]], 1)

    w = np.full(N_X, 1.0 / N_X)
    err = gw.compute_errors(snapshots, w, x_sources, train, test, gw.build_bases(snapshots(train), w)[0], batch=10)
    for m, e in err.items():
        ok = np.isfinite(e) & np.isfinite(err["propre"])
        assert np.all(e[ok] >= err["propre"][ok] - 1e-7), m
    j = gw.N_BASES.index(10)
    assert np.all(np.isfinite(err["grassmann_2"][j]))
    assert err["grassmann_2"][j].max() < 0.5 * err["voisin"][j].max()


@pytest.mark.parametrize("config", ["region_SEM+reduit", "POD_seul"])
def test_online_models_match_hybrid(config):
    """Les modeles a operateurs precalcules donnent les memes champs que cw.Hybrid, qui projette tout sur les ddl."""
    p = _problem(*DENSE)
    iF, iR = p.configs[config]
    w, x_train, n = p.w[iR], p.x_sources[p.train], 4
    S = simulate_snapshots(p, p.g[:, p.train])[iR]
    part = gw.split_problem(p, iF, iR)
    local, pairs, glob = (gw.pod_groups(S, w, k)[0] for k in (1, 2, p.train.size))
    assert (len(local), len(pairs), len(glob)) == (17, 16, 1)
    s = p.test[3]
    x, g = p.x_sources[s], p.g[:, [s]]
    i = gr.left_node(x_train, x)
    assert x_train[i] <= x <= x_train[i + 1]
    expected = {"grassmann_2": gr.GrassmannInterpolator(x_train, [P[:, :n] for P in local], w, 2, gw.MARGE)(x),
                "grassmann_6": gr.GrassmannInterpolator(x_train, [P[:, :n] for P in local], w, 6, gw.MARGE, True)(x),
                "paire": pairs[i][:, :n], "globale": glob[0][:, :n]}
    for method, Phi in expected.items():
        bases = {"paire": pairs, "globale": glob}.get(method, local)
        Q, red = gw.prepare_online(part, x_train, w, method, n, bases)(x)
        u = gw.OnlineModel(part, Q, red, g).snapshots(p.snap)
        hybrid, ref = cw.Hybrid(p, iF, iR, np.ascontiguousarray(Phi), g), []
        for step in range(p.nsteps):
            hybrid.advance(step)
            if step + 1 in p.snap:
                ref.append(hybrid.field()[:, 0])
        ref = np.stack(ref, axis=1)
        assert np.linalg.norm(u - ref) < 1e-9 * np.linalg.norm(ref), method


def test_full_study_writes_consistent_results(tmp_path, monkeypatch):
    monkeypatch.setattr(gw, "BASES_ROM", {"grassmann_2": (4,), "paire": (4, 10), "globale": (10, 40, 10 ** 6)})
    monkeypatch.setattr(gw, "SOURCES_TEMPS", 2)
    monkeypatch.setattr(gw, "REPETITIONS_TEMPS", 1)
    a = gw.parse_args([*OPTIONS, *DENSE, "--output", str(tmp_path)])
    assert a.output == tmp_path / "n_train_17"
    cw.run_logged(gw.run, a)
    for name in ("erreur_N.png", "energie_cumulee.png", "erreur_position.png", "angles.png", "resultats.csv",
                 "erreur_cout.png"):
        assert (a.output / name).stat().st_size > 0, name
    with open(a.output / "modele_reduit.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 5                                  # 2 configurations ; N trop grand ignore
    for config in ("region_SEM+reduit", "POD_seul"):           # la base globale converge avec N
        e10, e40 = (float(r["erreur_pire_cas"]) for r in rows
                    if r["configuration"] == config and r["methode"] == "globale")
        assert e40 < 0.2 * e10, config


def test_coordinates_by_size_match_truncated_interpolators():
    """Bases emboitees : une seule base Q par bloc donne les memes espaces que des interpolateurs tronques separes."""
    rng = np.random.default_rng(12)
    w, mu, sizes = _weights(rng), np.linspace(0.0, 1.0, 6), [2, 5, N]
    family = _smooth_family(rng, w)
    bases = [family(m) for m in mu]
    for k in (2, 4, 6):
        interp = gr.CompactGrassmannInterpolator(mu, bases, w, n_nodes=k, margin=0.0, fallback=True)
        for x in (0.03, 0.47, 0.9):
            coordinates, block = interp.coordinates_by_size(x, sizes)
            for n, Y in zip(sizes, coordinates):
                reference = gr.GrassmannInterpolator(mu, [P[:, :n] for P in bases], w, k, 0.0, fallback=True)
                assert Y.shape[1] == n and _gap(block.Q @ Y, reference(x), w) < 1e-11


# --------------------------------------------------- erreur_frequence.py
@pytest.mark.parametrize("options", [(), OPTIONS])
def test_region_and_sources_do_not_depend_on_frequency(options):
    a = cw.parse_args([*options])
    ref = cw.build_problem(a)
    for ratio in (0.5, 1.0, 1.5):
        b = ef.at_frequency(a, ratio * a.f0, ref.region)
        p = cw.build_problem(b)
        assert np.allclose(p.region, ref.region) and np.allclose(p.x_sources, ref.x_sources)
        if a.geometrie == "bloc":                              # lambda_0 = c_sable / f0, meme si la region est imposee
            assert np.isclose(p.lam, ref.lam / ratio)
        # jamais moins de noeuds par longueur d'onde, ni de snapshots par periode
        assert b.f0 / b.elements[0] <= a.f0 / a.elements[0] and b.f0 / b.n_snapshots <= a.f0 / a.n_snapshots


def test_frequency_study(tmp_path, monkeypatch):
    """A la frequence de reference, memes erreurs que l'etude selon N ; a N fixe, l'erreur de la base globale
    augmente avec f0."""
    monkeypatch.setattr(ef, "N_TRAIN", 17)
    a = ef.parse_args([*OPTIONS, "--n-sources", "33", "--n-train", "5", "--output", str(tmp_path),
                       "--N", "10", "5", "--frequences", "4", "2"])
    assert a.frequences == [2, 4] and a.N == [5, 10] and a.n_train == 17       # --n-train est sans effet
    cw.run_logged(ef.run, a)
    for n in a.N:
        assert (tmp_path / f"erreur_frequence_N{n}.png").stat().st_size > 0
    with open(tmp_path / "resultats.csv") as f:
        rows = {(float(r["f0"]), r["methode"], int(r["N"])): float(r["erreur_pire_cas"]) for r in csv.DictReader(f)}
    stats = gw.summarize(gw.projection_data(cw.build_problem(a), a.taille_lot, a.N)[-1])
    for m, st in stats.items():
        assert np.allclose([rows[4, m, n] for n in a.N], st[:, 0], rtol=1e-3, equal_nan=True), m
    assert rows[2, "globale", 10] < rows[4, "globale", 10]


# --------------------------------------------------- erreur_distance_sources.py
def test_training_positions():
    grids = ed.training_positions(230.0, 370.0, (7.0, 28.0, 14.1))
    assert [g.size for g in grids] == [6, 11, 21]          # distances ajustees, de la plus grande a la plus petite
    for g, h in zip(grids, (28.0, 14.0, 7.0)):
        assert g[0] == 230.0 and g[-1] == 370.0 and np.allclose(np.diff(g), h)
    with pytest.raises(ValueError):
        ed.training_positions(230.0, 370.0, (70.0,))       # pas assez de sources pour grassmann_6


def test_distance_study(tmp_path, monkeypatch):
    """`propre` ne depend pas de h et borne les autres methodes ; les erreurs sont celles d'un calcul direct."""
    monkeypatch.setattr(ed, "N_TEST", 12)
    a = ed.parse_args([*OPTIONS, "--N", "8", "4", "--distances", "1", "--output", str(tmp_path)])
    assert a.N == [4, 8]
    p = cw.build_problem(a)
    x_lo, x_hi = p.x_sources[[0, -1]]
    a.distances = [(x_hi - x_lo) / m for m in (6, 12, 24)]
    cw.run_logged(ed.run, a)
    for n in a.N:
        assert (tmp_path / f"erreur_distance_N{n}.png").stat().st_size > 0
    with open(tmp_path / "resultats.csv") as f:
        rows = {(int(r["n_train"]), r["methode"], int(r["N"])): float(r["erreur_pire_cas"]) for r in csv.DictReader(f)}
    for n in a.N:
        best = rows[7, "propre", n]
        assert all(e >= best * (1 - 1e-5) for (_, _, size), e in rows.items() if size == n)
        assert rows[13, "propre", n] == best == rows[25, "propre", n]
        assert rows[25, "voisin", n] < rows[7, "voisin", n]
    # Calcul direct pour h = (x_hi - x_lo) / 12 et la methode `voisin`
    x_train, x_test, w = np.linspace(x_lo, x_hi, 13), ed.test_positions(x_lo, x_hi), p.w[p.idx_R]
    S, U = (simulate_snapshots(p, source_matrix(p, x))[p.idx_R] for x in (x_train, x_test))
    local = gw.pod_groups(S, w, 1)[0]
    direct = []
    for j, x in enumerate(x_test):
        Phi, u = local[np.argmin(np.abs(x_train - x))][:, :8], U[:, j]
        rest = u - Phi @ (Phi.T @ (w[:, None] * u))
        direct.append(np.sqrt(np.sum(w @ rest ** 2) / np.sum(w @ u ** 2)))
    assert np.isclose(rows[13, "voisin", 8], max(direct), rtol=1e-5)
