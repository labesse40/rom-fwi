"""Unit tests for the parabolic line-search machinery
(utilities2D.optim).

The fits are validated against hand-built quadratic curves whose exact
minimizer is known analytically (independent oracle: J0, b, c are
chosen, the probe values are COMPUTED from that model, and the recovered
alpha* is compared with -b/(2c)). Non-convex data must be rejected,
never extrapolated. The compact line search must recover the minimum of
a quadratic through any evaluator, confirm the vertex by evaluation, and
refuse a direction that is not a descent direction.

Serial run: pytest tests/test_line_search.py
"""
import numpy as np
import pytest


from utilities2D.optim import SteepestDescentOptimizer, SteepestDescentOptimizerROM
from utilities2D.optim.linesearch import parabolic_fit_slope, parabolic_fit_3pt, sweep_argmin_and_convexity


# --------------------------------------------------------------- oracle fits
def _quad(J0, b, c, alpha):
    return J0 + b * alpha + c * alpha * alpha


@pytest.mark.parametrize("J0,b,c", [(10.0, -4.0, 2.0), (1.0, -1.0, 0.5), (3.0, -7.5, 1.25)])
def test_fit_slope_exact_quadratic(J0, b, c):
    alpha1 = 0.3
    alpha_star, ok = parabolic_fit_slope(J0, b, alpha1, _quad(J0, b, c, alpha1))
    assert ok
    assert alpha_star == pytest.approx(-b / (2 * c), rel=1e-12)


def test_fit_slope_concave_rejected():
    # c < 0: concave model, no minimum to take
    alpha_star, ok = parabolic_fit_slope(1.0, -1.0, 0.4, _quad(1.0, -1.0, -2.0, 0.4))
    assert not ok
    assert alpha_star is None


def test_fit_slope_linear_rejected():
    # J exactly linear in alpha (zero curvature): rejected
    alpha_star, ok = parabolic_fit_slope(1.0, -2.0, 0.5, 1.0 - 2.0 * 0.5)
    assert not ok
    assert alpha_star is None


@pytest.mark.parametrize("J0,b,c,a1,a2",
                         [(0.0, -2.0, 1.0, 0.5, 2.0),
                          (5.0, -3.0, 0.5, 0.4, 1.6),
                          (2.0, -0.1, 0.05, 1.0, 3.0)])
def test_fit_3pt_exact_quadratic(J0, b, c, a1, a2):
    alpha_star, ok = parabolic_fit_3pt(J0, a1, _quad(J0, b, c, a1), a2, _quad(J0, b, c, a2))
    assert ok
    assert alpha_star == pytest.approx(-b / (2 * c), rel=1e-12)


def test_fit_3pt_concave_rejected():
    _, ok = parabolic_fit_3pt(1.0, 0.4, _quad(1.0, -1.0, -2.0, 0.4),
                              0.8, _quad(1.0, -1.0, -2.0, 0.8))
    assert not ok


def test_fit_3pt_collinear_rejected():
    # J linear in alpha: the three points do not define a parabola
    _, ok = parabolic_fit_3pt(1.0, 0.5, 0.5, 1.5, -0.5)
    assert not ok


# --------------------------------------------------- sampled-curve analysis
def test_sweep_convex_bracket():
    alphas = [1.0, 2.0, 3.0, 4.0]
    Js = [3.0, 1.0, 2.0, 5.0]  # minimum at 2.0, bracket (3, 1, 2) is convex
    star, convex = sweep_argmin_and_convexity(alphas, Js)
    assert star == 2.0
    assert convex == 1


def test_sweep_min_at_endpoint_flag_zero():
    # minimum at either endpoint: not bracketed, convexity undetermined
    star, convex = sweep_argmin_and_convexity([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert star == 3.0
    assert convex == 0

    star, convex = sweep_argmin_and_convexity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert star == 1.0
    assert convex == 0


# ------------------------------------------------------- compact line search
def _optimizer(strategy, alpha, extra=None):
    opts = {"alpha": alpha, "line_search": strategy}
    if extra:
        opts.update(extra)
    return SteepestDescentOptimizer(
        func=lambda x, *a: 0.0,  # unused: evaluate() is injected per test
        bounds=[[-1e6, 1e6]],
        options=opts,
    )


@pytest.mark.parametrize("strategy", ["parabolic_slope", "parabolic3"])
def test_line_search_recovers_quadratic_minimum(strategy):
    J0, b, c = 4.0, -2.0, 1.0  # exact minimum at alpha* = 1.0, J* = 3.0
    opt = _optimizer(strategy, alpha=0.3)

    def evaluate(alpha):
        return _quad(J0, b, c, alpha)

    x = np.zeros(1)
    d = np.ones(1)  # descent: <d, grad_j> = b < 0
    grad_j = np.array([b])

    result = opt.parabolic_line_search(x, d, grad_j, J0, evaluate)
    assert result is not None
    alpha_star, Jstar, xup = result
    assert alpha_star == pytest.approx(1.0, rel=1e-9)
    assert Jstar == pytest.approx(3.0, rel=1e-9)
    assert xup[0] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("strategy", ["parabolic_slope", "parabolic3"])
def test_line_search_rejects_concave(strategy):
    J0, b, c = 4.0, -2.0, -1.0  # concave along d: no minimum, must fall back
    opt = _optimizer(strategy, alpha=0.3)

    def evaluate(alpha):
        return _quad(J0, b, c, alpha)

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]), J0, evaluate)
    assert result is None


def test_line_search_rejects_non_descent_direction():
    opt = _optimizer("parabolic_slope", alpha=0.3)
    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([1.0]),
                                     1.0, lambda a: a)
    assert result is None


def test_line_search_confirms_vertex_by_evaluation():
    # From a probe far below the true step scale, the curvature is a
    # second difference buried under the rounding noise of J: the probe
    # must escalate until the quadratic contribution is resolvable, and
    # the vertex must be confirmed by its own evaluation. Recovery is
    # to the resolvable-probe accuracy (~1e-3 here), not exact -- exact
    # recovery at a resolvable probe is covered by
    # test_line_search_recovers_quadratic_minimum.
    J0, b, c = 4.0, -2.0, 1.0
    opt = _optimizer("parabolic_slope", alpha=1e-8)
    calls = []

    def evaluate(alpha):
        calls.append(alpha)
        return _quad(J0, b, c, alpha)

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]), J0, evaluate)
    assert result is not None
    alpha_star, Jstar, _ = result
    assert calls[0] == pytest.approx(1e-8)       # initial probe
    assert len(calls) >= 3                        # at least one escalation + vertex
    assert len(calls) <= 8                        # bounded escalation
    assert calls[-1] == pytest.approx(alpha_star)  # vertex confirmed by evaluation
    assert alpha_star == pytest.approx(1.0, rel=5e-3)
    assert Jstar == pytest.approx(3.0, rel=1e-3)


# =============================================================================
# Escalated / Brent strategies: "parabolic_escalate" and "parabolic_brent".
# Phase 1 brackets the minimum by geometric escalation of the probe (the
# cost is often flat near alpha=0: the true step typically sits 3-4x
# beyond the initial probe and a parabola fitted inside the flat zone
# underestimates it ~2x). Phase 2 is one inverse-parabola jump
# (escalate) or a Brent refinement whose golden-section guard halves the
# bracket on degenerate parabolas (bisection fallback).
# =============================================================================

@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_recovers_quadratic_minimum(strategy):
    J0, b, c = 4.0, -2.0, 1.0  # exact minimum at alpha* = 1.0, J* = 3.0
    opt = _optimizer(strategy, alpha=0.3,
                     extra={"escalate_factor": 2.0, "max_escalate": 12})

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]),
                                     J0, lambda a: _quad(J0, b, c, a))
    assert result is not None
    alpha_star, Jstar, xup = result
    # The bracketing samples lie ON the true parabola: the inverse
    # parabola recovers the exact vertex.
    assert alpha_star == pytest.approx(1.0, rel=1e-9)
    assert Jstar == pytest.approx(3.0, rel=1e-9)
    assert xup[0] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_escapes_flat_zone(strategy):
    # Flat-zone pathology: probe scale 1e-4 for a true step of 1.0.
    # The escalation must jump the probe scale (factor 4 here) until the
    # cost rises, then the inverse parabola through three bracketing
    # samples recovers the exact minimum -- where a parabola fitted
    # inside the flat zone would underestimate the step by orders of
    # magnitude.
    J0, b, c = 4.0, -2.0, 1.0
    opt = _optimizer(strategy, alpha=1e-4,
                     extra={"escalate_factor": 4.0, "max_escalate": 8})

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]),
                                     J0, lambda a: _quad(J0, b, c, a))
    assert result is not None
    alpha_star, Jstar, _ = result
    assert alpha_star == pytest.approx(1.0, rel=1e-6)
    assert Jstar == pytest.approx(3.0, rel=1e-6)


def test_brent_survives_noisy_curve():
    # Non-parabolic, locally non-convex curve: some inverse parabolas
    # degenerate, and the golden-section guard (the dichotomic half of
    # the strategy) must keep the bracket shrinking. Bounded evaluations,
    # a real decrease near the smooth minimum returned.
    def noisy(alpha):
        return 4.0 - 2.0 * alpha + alpha * alpha + 0.05 * np.sin(30.0 * alpha)

    opt = _optimizer("parabolic_brent", alpha=0.01,
                     extra={"escalate_factor": 4.0, "max_escalate": 6,
                            "brent_tol": 1e-2})
    calls = []

    def evaluate(a):
        calls.append(a)
        return noisy(a)

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([-2.0]),
                                     4.0, evaluate)
    assert result is not None
    alpha_star, Jstar, _ = result
    assert Jstar < 3.2              # near the smooth minimum (1.0, 3.0)
    assert 0.2 < alpha_star < 2.0
    assert len(calls) <= 20          # escalation + guarded refinement


def test_brent_evaluation_budget_bounded():
    J0, b, c = 4.0, -2.0, 1.0
    opt = _optimizer("parabolic_brent", alpha=0.3,
                     extra={"escalate_factor": 2.0, "max_escalate": 6,
                            "brent_tol": 1e-2})
    calls = []

    def evaluate(a):
        calls.append(a)
        return _quad(J0, b, c, a)

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]),
                                     J0, evaluate)
    assert result is not None
    alpha_star, Jstar, _ = result
    assert alpha_star == pytest.approx(1.0, rel=1e-9)
    assert Jstar == pytest.approx(3.0, rel=1e-9)
    assert len(calls) <= 5 + 2 * 6   # escalation + refinement budget


@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_contracts_when_first_probe_overshoots(strategy):
    # alpha0 (the previous committed step) lies far beyond the minimum,
    # J(alpha0) > J(0). The search must contract the probe until it
    # decreases the cost and still recover the minimum, instead of
    # declining (which would send the caller to the geometric fallback).
    J0, b, c = 4.0, -2.0, 1.0  # minimum at alpha* = 1.0
    opt = _optimizer(strategy, alpha=10.0,
                     extra={"escalate_factor": 2.0, "max_escalate": 8})
    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]),
                                     J0, lambda a: _quad(J0, b, c, a))
    assert result is not None
    alpha_star, Jstar, _ = result
    assert alpha_star == pytest.approx(1.0, rel=1e-9)
    assert Jstar == pytest.approx(3.0, rel=1e-9)


@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_rejects_when_nothing_decreases(strategy):
    # First probe already above J(0): the bracket degenerates to [0,
    # alpha0] with its minimum at alpha=0 -- nothing to gain, the
    # strategy must decline (geometric fallback in the caller).
    opt = _optimizer(strategy, alpha=0.1,
                     extra={"escalate_factor": 2.0, "max_escalate": 4})
    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([-2.0]),
                                     4.0, lambda a: 4.0 + a)
    assert result is None


@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_rejects_non_descent_direction(strategy):
    # slope >= 0 along d: no direction to search, regardless of budget.
    opt = _optimizer(strategy, alpha=0.3,
                     extra={"escalate_factor": 2.0, "max_escalate": 4})
    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([1.0]),
                                     1.0, lambda a: 1.0)
    assert result is None


@pytest.mark.parametrize("strategy", ["parabolic_escalate", "parabolic_brent"])
def test_escalated_concave_returns_best_evaluated_decrease(strategy):
    # J concave along d (no minimum): the escalation exhausts its budget
    # on a monotonically decreasing curve. The contract is the
    # CONSERVATIVE DECREASE: the best EVALUATED sample is returned,
    # never an invented vertex -- the caller gets a real decrease or
    # nothing.
    J0, b, c = 4.0, -2.0, -1.0
    opt = _optimizer(strategy, alpha=0.3,
                     extra={"escalate_factor": 2.0, "max_escalate": 4})
    calls = []

    def evaluate(a):
        calls.append(a)
        return _quad(J0, b, c, a)

    result = opt.parabolic_line_search(np.zeros(1), np.ones(1), np.array([b]),
                                     J0, evaluate)
    assert result is not None
    alpha_star, Jstar, _ = result
    assert Jstar < J0
    assert alpha_star in calls      # only real evaluations, never invented


# =============================================================================
# SteepestDescentOptimizerROM state machine, with mock evaluators.
# These tests check MODE SELECTION and EVALUATOR ROUTING, not physics:
# which basis mode each iteration uses ("none"/"fused"/"current"), that the
# full-order evaluator (func_full) is called exactly when classicprod runs,
# that gamma_k < gamma_min flips the iteration to classicprod with zero ROM
# evaluations, and that the metrics file records it. Analytic quadratics /
# quartics play the role of func/func_full/jac.
# =============================================================================


def _rom_mock_1d(cost, grad):
    """Build (jac, func_rom, func_full, counters) for a 1-parameter analytic cost.

    Matches the real calling conventions of SteepestDescentOptimizerROM:
      - jac(x, *args, compute_full_cf=?, basis_mode=?, frechet_order=?)
        returns (grad_j, d_raw, J) when compute_full_cf else (grad_j, d_raw);
        d_raw is the raw gradient (the optimizer negates and normalizes it).
      - func(x, *args, alpha=a): ROM cost at x + a * unit(-grad(x)) -- the
        reduced solver applies the alpha shift along the direction baked
        into the basis; for "current" that is exactly the search direction.
      - func_full(x, *args): full-order cost at x (the trial point is
        pre-shifted by the optimizer).
    Counters count evaluator ROUTING: "full" only counts func_full calls
    (extra full-order propagations), "rom" only ROM cost evaluations.
    """
    calls = {"full": 0, "rom": 0}

    def jac(x, *a, compute_full_cf=False, basis_mode=None, **kw):
        m = float(x[0])
        g = grad(m)
        jac.modes.append(basis_mode)  # mode the optimizer requested
        d_raw = np.array([g])
        if compute_full_cf:
            return np.array([g]), d_raw, cost(m)
        return np.array([g]), d_raw

    jac.modes = []  # basis_mode requested by the optimizer, per iteration

    def func_rom(x, *a, alpha=None, **kw):
        calls["rom"] += 1
        m = float(x[0])
        g = grad(m)
        dhat = -g / abs(g) if abs(g) > 0 else 0.0
        return cost(m + (alpha if alpha is not None else 0.0) * dhat)

    def func_full(x, *a, **kw):
        calls["full"] += 1
        return cost(float(x[0]))

    return jac, func_rom, func_full, calls


# Band index logged by the optimizer; no model parametrization (generic).
_BAND = 3.0
_BOUNDS = [[-10.0, 10.0]]


def _make_rom_opt(func_rom, jac, func_full, opts):
    return SteepestDescentOptimizerROM(
        func=func_rom, jac=jac, bounds=_BOUNDS, callback=None,
        options=opts, func_full=func_full, parametrization=None)


class TestROMOptimizerStateMachine:

    def test_previous_mode_full_order_then_fused(self, tmp_path, monkeypatch):
        """basis_direction='previous': iter 0 has no previous direction of this
        band, so it must run a full-order classic-prod line search through
        func_full; iter 1 must run the fused ROM line search (no func_full
        call). The optimizer converges on the analytic quadratic."""
        monkeypatch.chdir(tmp_path)
        cost = lambda m: (m - 1.0) ** 2
        grad = lambda m: 2.0 * (m - 1.0)
        jac, func_rom, func_full, calls = _rom_mock_1d(cost, grad)
        opts = {"line_search": "parabolic_slope", "basis_direction": "previous",
                "frechet_order": 1, "gamma_min": -1.0, "max_classic_fallback": 1,
                "maxiter": 2}
        opt = _make_rom_opt(func_rom, jac, func_full, opts)
        x = opt.optimize(np.array([3.0]), band=_BAND)
        # iter 0: no previous direction -> basis_mode "none" -> classicprod;
        # iter 1: fused ROM line search
        assert jac.modes == ["none", "fused"]
        assert calls["rom"] >= 1            # iter 1 did evaluate the ROM
        assert calls["full"] >= 3           # iter 0 probes + vertex
        assert (tmp_path / "fwi_linesearch_metrics.txt").exists()
        assert abs(float(x[0]) - 1.0) < 1e-3   # converged to the minimum

    def test_previous_gamma_fallback_is_classicprod(self, tmp_path, monkeypatch):
        """Quartic cost: the normalized descent direction is constant, so
        gamma_k = 1.0 at every iter >= 1; with gamma_min=2.0 the state machine
        must flip those iterations to classic-prod and the ROM evaluator
        must never be called."""
        monkeypatch.chdir(tmp_path)
        cost = lambda m: (m - 1.0) ** 4 + (m - 1.0) ** 2
        grad = lambda m: 4.0 * (m - 1.0) ** 3 + 2.0 * (m - 1.0)
        jac, func_rom, func_full, calls = _rom_mock_1d(cost, grad)
        opts = {"line_search": "parabolic_slope", "basis_direction": "previous",
                "frechet_order": 1, "gamma_min": 2.0, "max_classic_fallback": 5,
                "maxiter": 3}
        opt = _make_rom_opt(func_rom, jac, func_full, opts)
        x = opt.optimize(np.array([3.0]), band=_BAND)
        assert jac.modes == ["none", "fused", "fused"]
        assert calls["rom"] == 0           # gamma below threshold: no ROM run
        assert calls["full"] >= 6          # every iteration ran full order
        # metrics file: one line per iteration, all classicprod
        lines = (tmp_path / "fwi_linesearch_metrics.txt").read_text().splitlines()
        assert len(lines) == 3
        for ln in lines:
            assert "mode=classicprod" in ln
        assert "gamma_dir=1.0" in lines[1]  # gamma recorded from iter 1 on
        assert abs(float(x[0]) - 1.0) < 0.1

    def test_current_mode_needs_no_func_full(self, tmp_path, monkeypatch):
        """basis_direction='current': the basis direction is the one the
        gradient run just built, so no full-order fallback and no func_full
        required -- the constructor must accept func_full=None and never
        touch a full-order evaluator."""
        monkeypatch.chdir(tmp_path)
        cost = lambda m: (m - 1.0) ** 2
        grad = lambda m: 2.0 * (m - 1.0)
        jac, func_rom, func_full, calls = _rom_mock_1d(cost, grad)
        opts = {"line_search": "parabolic_slope", "basis_direction": "current",
                "frechet_order": 1, "gamma_min": -1.0, "max_classic_fallback": 1,
                "maxiter": 2}
        opt = _make_rom_opt(func_rom, jac, None, opts)
        x = opt.optimize(np.array([3.0]), band=_BAND)
        assert jac.modes == ["current", "current"]
        assert calls["rom"] >= 1
        assert calls["full"] == 0          # func_full never touched
        assert abs(float(x[0]) - 1.0) < 1e-3

    def test_previous_requires_func_full(self, tmp_path, monkeypatch):
        """basis_direction='previous' without a full-order evaluator is a
        configuration error: the iter-0 fallback would have nothing to
        run. The constructor must fail fast."""
        monkeypatch.chdir(tmp_path)
        cost = lambda m: (m - 1.0) ** 2
        grad = lambda m: 2.0 * (m - 1.0)
        jac, func_rom, func_full, calls = _rom_mock_1d(cost, grad)
        opts = {"line_search": "parabolic_slope", "basis_direction": "previous",
                "frechet_order": 1, "gamma_min": -1.0, "max_classic_fallback": 1}
        with pytest.raises(ValueError):
            _make_rom_opt(func_rom, jac, None, opts)


# =============================================================================
# iter_classic_prod + curvature_correction: the two levers that address
# the two error sources of the fused ROM step. Error 1 (minimise the ROM
# curve EXACTLY instead of a one-probe parabola) is parabolic_escalate
# routed on the ROM evaluator -- activation, not code. Error 2 is the
# direction bias of the basis. The levers tested here:
#   - iter_classic_prod="parabolic_slope": prudent full-order line search at
#     classic-prod iterations, so an escalated iteration 0 does not
#     collapse gamma_k for the fused iteration 1.
#   - curvature_correction=True: recalibration -- the ROM minimum located
#     first, then ONE full-order probe at that alpha re-anchors the
#     parabola tangent at alpha=0 on the true d_k curve; commit at the
#     vertex (budget: 1 forward on top of the gradient, as for the
#     one-probe "parabolic_slope" search). "3pt" keeps the legacy
#     three-point slope-free refit (probes bracketing the exact ROM vertex).
#   - Direction taper: components of d pointing outward at cells
#     already saturated at a model bound are zeroed -- np.clip freezes
#     those cells for every alpha>0, so their slope share is never
#     realized. The alpha-finding techniques themselves are unchanged:
#     they operate on whatever direction they are given.
# Mocks: quartic cost J(u) = u^2 + 0.3 u^4 with u = m-1 (non-quadratic so
# one exact line search does NOT converge, keeping iteration 1 alive);
# ROM curve evaluated at m - k*alpha (basis-direction bias k=2), i.e.
# the ROM minimizer sits at 1/k of the true step along d_k.
# =============================================================================

def _quartic_cost(m):
    u = m - 1.0
    return u * u + 0.3 * u ** 4


def _quartic_grad(m):
    u = m - 1.0
    return 2.0 * u + 1.2 * u ** 3


def _mock_rom_fused(cost, grad, rom_bias=2.0, cliff=None, cliff_cost=1000.0):
    """ROM-workflow mock with a basis-direction bias.

    func_rom(x, alpha) evaluates the cost at m - rom_bias*alpha (the basis
    direction d_{k-1}: a step alpha along it moves rom_bias*alpha in
    model space), so its minimizer sits at 1/rom_bias of the true step.
    cliff: optional model-space threshold below which func_full returns
    cliff_cost + |m| (default a huge cost: rejection guard; a hugely
    NEGATIVE cost makes the recalibration probe fall below the alpha=0
    tangent line: non-convex parabola guard).
    """
    calls = {"full": 0, "rom": 0}

    def jac(x, *a, compute_full_cf=False, basis_mode=None, **kw):
        m = float(x[0])
        g = grad(m)
        jac.modes.append(basis_mode)
        d_raw = np.array([g])
        if compute_full_cf:
            return np.array([g]), d_raw, cost(m)
        return np.array([g]), d_raw

    jac.modes = []

    def func_rom(x, *a, alpha=None, **kw):
        calls["rom"] += 1
        m = float(x[0])
        return cost(m - rom_bias * (alpha if alpha is not None else 0.0))

    def func_full(x, *a, **kw):
        calls["full"] += 1
        m = float(x[0])
        if cliff is not None and m < cliff:
            return cliff_cost + abs(m)
        return cost(m)

    return jac, func_rom, func_full, calls


_ROM_TEST_OPTS_BASE = {
    "line_search": "parabolic_escalate", "iter_classic_prod": "parabolic_slope",
    "basis_direction": "previous", "frechet_order": 1, "gamma_min": -1.0,
    "max_classic_fallback": 3, "alpha": 1e-8, "maxiter": 2,
    "escalate_factor": 2.0, "max_escalate": 12,
}


class TestIterClassicProd:

    def test_prudent_iter0_bounds_full_order_probes(self, tmp_path, monkeypatch):
        """With iter_classic_prod='parabolic_slope', the classic-prod
        iteration 0 runs the one-probe slope fit on the full evaluator
        (~5 calls); without it (default = escalate), iteration 0 burns
        the whole escalation budget of full-order probes (~12+)."""
        results = {}
        for label, opts in (("prudent", dict(_ROM_TEST_OPTS_BASE)),
                            ("default", {k: v for k, v in _ROM_TEST_OPTS_BASE.items()
                                         if k != "iter_classic_prod"})):
            (tmp_path / label).mkdir(exist_ok=True)
            monkeypatch.chdir(tmp_path / label)
            jac, func_rom, func_full, calls = _mock_rom_fused(_quartic_cost, _quartic_grad)
            opt = _make_rom_opt(func_rom, jac, func_full, opts)
            x = opt.optimize(np.array([3.0]), band=_BAND)
            results[label] = (calls["full"], x)
        n_prudent, x_prudent = results["prudent"]
        n_default, x_default = results["default"]
        assert n_prudent <= 8, f"slope iter0 should be ~5 full evals, got {n_prudent}"
        assert n_default >= 12, f"escalated iter0 should burn >=12 probes, got {n_default}"
        # Both runs stay in the intended mode sequence.
        assert jac.modes == ["none", "fused"]


class TestCurvatureCorrection:

    """curvature_correction=True is the recalibration: the ROM minimum
    found first, then ONE full-order probe at alpha_rom, parabola tangent
    at alpha=0 through the probe, commit at its vertex -- the budget of
    the one-probe "parabolic_slope" search. curvature_correction="3pt"
    keeps the legacy three-point slope-free refit."""

    def test_recalibration_moves_step_to_true_scale(self, tmp_path, monkeypatch):
        """The ROM minimizer (bias k=2) sits at half the true step; the
        recalibration probe at alpha_rom measures the curvature of the TRUE d_k
        curve and commits at the tangent-parabola vertex -- lower TRUE
        cost than the uncorrected run, for exactly ONE extra full-order
        evaluation."""
        xs = {}
        for label, corr in (("uncorr", False), ("corr", True)):
            d = tmp_path / label
            d.mkdir(exist_ok=True)
            monkeypatch.chdir(d)
            jac, func_rom, func_full, calls = _mock_rom_fused(_quartic_cost, _quartic_grad)
            opts = dict(_ROM_TEST_OPTS_BASE, curvature_correction=corr)
            opt = _make_rom_opt(func_rom, jac, func_full, opts)
            x = opt.optimize(np.array([3.0]), band=_BAND)
            xs[label] = (float(x[0]), calls["full"])
        x_uncorr, n_full_uncorr = xs["uncorr"]
        x_corr, n_full_corr = xs["corr"]
        # True-cost comparison (both evaluated on the same analytic cost).
        assert _quartic_cost(x_corr) < _quartic_cost(x_uncorr)
        assert abs(x_corr - 1.0) < abs(x_uncorr - 1.0)
        # The recalibration pays exactly ONE probe in the fused iteration.
        assert n_full_corr == n_full_uncorr + 1
        # Metrics record which path the fused iteration took.
        lines = (tmp_path / "corr" / "fwi_linesearch_metrics.txt").read_text().splitlines()
        assert any("mode=fused-parabolic_escalate-corr-recal" in ln for ln in lines), lines
        lines_u = (tmp_path / "uncorr" / "fwi_linesearch_metrics.txt").read_text().splitlines()
        assert any("mode=fused-parabolic_escalate " in ln for ln in lines_u), lines_u

    def test_recalibration_vertex_is_exact_on_quadratic_curve(self, tmp_path, monkeypatch):
        """On an exactly quadratic true curve the recalibration is algebra:
        c measured at ANY probe recovers the true curvature, so the
        vertex IS the true minimizer of the d_k curve -- the 2x basis
        bias is transported away exactly. Probed at the METHOD level: a
        full 2-iteration trajectory cannot show this (iteration 0's own
        slope fit already lands on the quadratic minimizer, leaving no
        gradient for iteration 1)."""
        monkeypatch.chdir(tmp_path)
        cost = lambda m: (m - 1.0) ** 2
        grad = lambda m: 2.0 * (m - 1.0)
        jac, func_rom, func_full, calls = _mock_rom_fused(cost, grad)
        opts = dict(_ROM_TEST_OPTS_BASE, curvature_correction=True)
        opt = _make_rom_opt(func_rom, jac, func_full, opts)
        m0 = 3.0
        x = np.array([m0])
        d = np.array([-1.0])            # descent direction, |d| = 1
        grad_j = np.array([grad(m0)])    # tangent slope s = -4 at alpha=0
        J = cost(m0)
        alpha_rom = 1.0                   # HALF the true step (bias 2x)
        a, jup, xup, suffix = opt._corrected_fused_step(
            x, d, grad_j, J, alpha_rom, ())
        assert suffix == "-corr-recal"
        # The vertex is the true minimizer along d: alpha* = 2, m = 1.
        assert abs(a - 2.0) < 1e-9, a
        assert abs(float(xup[0]) - 1.0) < 1e-9, xup
        # Predicted minimum of the parabola = true minimum = 0.
        assert abs(jup) < 1e-9, jup
        # Exactly ONE full-order probe was paid.
        assert calls["full"] == 1, calls

    def test_recalibration_guard_falls_back_to_measured_rom_step(self, tmp_path, monkeypatch):
        """When the probe lands below the alpha=0 tangent line the
        parabola is non-convex (c <= 0): no invented vertex. The probe
        has already bought the TRUE cost of the ROM step -- that step is
        committed, with the measured Jup.

        Deep negative well below the deterministic ROM step (m~1.585):
        the probe falls inside it, J1 far below the tangent -> c < 0."""
        xs = {}
        for label in ("uncorr", "guard"):
            d = tmp_path / label
            d.mkdir(exist_ok=True)
            monkeypatch.chdir(d)
            cliff = None if label == "uncorr" else 1.65
            cliff_cost = 1000.0 if label == "uncorr" else -1.0e4
            jac, func_rom, func_full, calls = _mock_rom_fused(
                _quartic_cost, _quartic_grad, cliff=cliff, cliff_cost=cliff_cost)
            # uncorr: plain ROM step, no correction; guard: recalibration whose
            # probe falls below the tangent line (c < 0).
            corr = False if label == "uncorr" else True
            opts = dict(_ROM_TEST_OPTS_BASE, curvature_correction=corr)
            opt = _make_rom_opt(func_rom, jac, func_full, opts)
            x = opt.optimize(np.array([3.0]), band=_BAND)
            xs[label] = (float(x[0]), calls["full"])
        x_uncorr, n_full_uncorr = xs["uncorr"]
        x_guard, n_full_guard = xs["guard"]
        lines = (tmp_path / "guard" / "fwi_linesearch_metrics.txt").read_text().splitlines()
        fused = [ln for ln in lines if "mode=fused" in ln]
        assert fused, lines
        assert any("-corr-rom" in ln for ln in fused), fused
        # The committed fused step is the ROM minimizer, untouched.
        assert "mode=fused-parabolic_escalate-corr-rom" in fused[0]
        assert x_guard == x_uncorr
        assert n_full_guard == n_full_uncorr + 1

    def test_3pt_legacy_refit_moves_step_to_true_scale(self, tmp_path, monkeypatch):
        """Legacy variant ("3pt"): the ROM minimizer (bias
        k=2) sits at half the true step; the three-point full-order refit
        bracketing the ROM vertex commits a step closer to the true
        minimizer -- lower TRUE cost than the uncorrected run, for its
        three extra probes."""
        xs = {}
        for label, corr in (("uncorr", False), ("corr", "3pt")):
            d = tmp_path / label
            d.mkdir(exist_ok=True)
            monkeypatch.chdir(d)
            jac, func_rom, func_full, calls = _mock_rom_fused(_quartic_cost, _quartic_grad)
            opts = dict(_ROM_TEST_OPTS_BASE, curvature_correction=corr)
            opt = _make_rom_opt(func_rom, jac, func_full, opts)
            x = opt.optimize(np.array([3.0]), band=_BAND)
            xs[label] = (float(x[0]), calls["full"])
        x_uncorr, n_full_uncorr = xs["uncorr"]
        x_corr, n_full_corr = xs["corr"]
        assert _quartic_cost(x_corr) < _quartic_cost(x_uncorr)
        assert abs(x_corr - 1.0) < abs(x_uncorr - 1.0)
        assert n_full_corr > n_full_uncorr
        lines = (tmp_path / "corr" / "fwi_linesearch_metrics.txt").read_text().splitlines()
        assert any("mode=fused-parabolic_escalate-corr3pt" in ln for ln in lines), lines

    def test_3pt_legacy_guard_falls_back_to_rom_step(self, tmp_path, monkeypatch):
        """Legacy guard: when the full-order refit is unusable the
        correction is skipped and the plain ROM step is committed --
        never an invented step.

        Trajectory (d normalized, |d|=1, deterministic mock): iter 0
        lands at m~2.1704; the escalated ROM search returns
        alpha_ROM~0.527 (m~1.585 on the true scale). The two correction
        probes at 0.7x / 1.5x alpha_ROM evaluate m~1.80 and m~1.38 --
        both clean. The fitted 3-point vertex lands at m~1.25: a cliff
        at 1.316 leaves both probes intact but makes the CONFIRMATION
        evaluation return a huge cost: not a decrease, so the refit is
        rejected and the ROM step commits untouched."""
        monkeypatch.chdir(tmp_path)
        jac, func_rom, func_full, calls = _mock_rom_fused(
            _quartic_cost, _quartic_grad, cliff=1.316)
        opts = dict(_ROM_TEST_OPTS_BASE, curvature_correction="3pt")
        opt = _make_rom_opt(func_rom, jac, func_full, opts)
        x = opt.optimize(np.array([3.0]), band=_BAND)
        lines = (tmp_path / "fwi_linesearch_metrics.txt").read_text().splitlines()
        fused = [ln for ln in lines if "mode=fused" in ln]
        assert fused, lines
        assert any("-corrskipped" in ln for ln in fused), fused
        # The committed fused step is the ROM minimizer, untouched.
        assert "mode=fused-parabolic_escalate-corrskipped" in fused[0]
        # Full-order probes were spent trying the correction.
        assert calls["full"] >= 4


class TestFrozenCellsTaper:
    def test_outward_bound_components_frozen(self, tmp_path, monkeypatch):
        """Cells already at a model bound with d pointing outward are held
        by np.clip for every alpha>0, so their share of d.g is never
        realized (it can reach ~25% of the slope). The optimizer must
        zero those components: the clipped curve then starts tangent to
        d.g and the slope-seeded classic-prod fit lands exactly on the
        feasible minimizer. Without the taper the same fit overshoots
        (its vertex steps var1 past its optimum to the bound, J 26
        instead of 25) -- the assertion on var1 discriminates."""
        monkeypatch.chdir(tmp_path)
        lo, hi = 0.0, 10.0

        def cost(m):
            return (m[0] + 5.0) ** 2 + (m[1] - 1.0) ** 2

        def jac(x, *a, compute_full_cf=False, basis_mode=None, **kw):
            g = np.array([2.0 * (x[0] + 5.0), 2.0 * (x[1] - 1.0)])
            if compute_full_cf:
                return g, np.copy(g), cost(x)
            return g, np.copy(g)

        def func_full(x, *a, **kw):
            return cost(np.clip(x, lo, hi))

        opts = dict(line_search="parabolic_slope", basis_direction="previous",
                    frechet_order=1, gamma_min=-1.0, max_classic_fallback=3,
                    alpha=1e-8, maxiter=1)
        opt = SteepestDescentOptimizerROM(
            func=lambda x, *a, **kw: 0.0, jac=jac, bounds=[[lo, hi]] * 2,
            callback=None, options=opts, func_full=func_full, parametrization="1/c2")
        x0 = np.array([lo, 4.0])  # var0 at its lower bound, gradient outward
        x = opt.optimize(x0, band=3.0)
        # var0 never leaves the bound; var1 lands on its feasible
        # minimizer -- only reachable with the frozen components zeroed
        # (untapered, the fit overshoots var1 to the bound: error 1.0).
        # Tolerance 1e-3: the slope fit's probe escalated to alpha~1e-5,
        # where the quadratic contribution (~1e-10) sits ~13x above the
        # rounding noise of J (ulp(34) ~ 7e-15) -- an intrinsic ~1e-4
        # vertex accuracy, not a taper defect.
        assert x[0] == lo
        assert abs(x[1] - 1.0) < 1e-3


class TestEvalTrueAtCommit:
    def test_true_cost_logged_per_commit(self, tmp_path, monkeypatch):
        """eval_true_at_commit evaluates the committed model full-order at
        EVERY iteration and logs Jtrue_commit -- the true-cost
        convergence curve neither method measures otherwise. Exactly one
        extra forward per committed iteration, and the trajectory is
        unchanged (same committed x as without the option)."""
        res = {}
        for label, opts in (("plain", dict(_ROM_TEST_OPTS_BASE)),
                            ("instr", dict(_ROM_TEST_OPTS_BASE, eval_true_at_commit=True))):
            d = tmp_path / label
            d.mkdir(exist_ok=True)
            monkeypatch.chdir(d)
            jac, func_rom, func_full, calls = _mock_rom_fused(_quartic_cost, _quartic_grad)
            opt = _make_rom_opt(func_rom, jac, func_full, opts)
            x = opt.optimize(np.array([3.0]), band=_BAND)
            res[label] = (x, calls["full"])
        x_plain, n_plain = res["plain"]
        x_instr, n_instr = res["instr"]
        # Trajectory unchanged.
        assert np.array_equal(x_plain, x_instr)
        # One extra full-order forward per committed iteration (2 here).
        assert n_instr == n_plain + 2
        lines = (tmp_path / "instr" / "fwi_linesearch_metrics.txt").read_text().splitlines()
        assert len(lines) == 2, lines
        assert all("Jtrue_commit=" in ln for ln in lines)
        # The last logged Jtrue_commit is the analytic true cost of the
        # final committed model (the mock's func_full computes exactly it).
        last_val = float(lines[-1].split("Jtrue_commit=")[1].split()[0])
        assert last_val == _quartic_cost(float(x_instr[0]))


# =============================================================================
# basis_policy (fused mode): "persistence" builds the basis at iteration k
# only if gamma_{k-1} >= gamma_min; "always" builds it at every iteration but
# the first of a band. Scripted gradients fix gamma: d_0 = e1, d_1 = e2
# (gamma_1 = 0), d_2 = e2 (gamma_2 = 1), d_3 = e2.
# =============================================================================

@pytest.mark.parametrize("policy, expected", [
    ("always", ["none", "fused", "fused", "fused"]),
    ("persistence", ["none", "fused", "none", "fused"]),
])
def test_basis_policy_persistence(policy, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = np.array([50.0, 50.0])
    quad = lambda x: 0.5 * float(np.sum((x - target) ** 2))
    grads = [np.array([1.0, 0.0])] + [np.array([0.0, 1.0])] * 3
    state = {"k": 0, "d": None}
    modes = []

    def jac(x, *args, compute_full_cf=False, basis_mode="none", frechet_order=1):
        modes.append(basis_mode)
        g = grads[min(state["k"], len(grads) - 1)]
        state["k"] += 1
        state["d"] = -g
        return (g, g, quad(x)) if compute_full_cf else (g, g)

    func = lambda x, *a, alpha=0.0: quad(x + alpha * state["d"])
    opt = SteepestDescentOptimizerROM(
        func, jac=jac, bounds=[[0.0, 100.0]],
        options={"alpha": 1.0, "line_search": "parabolic_escalate",
                 "iter_classic_prod": "parabolic_slope", "basis_direction": "previous",
                 "frechet_order": 1, "gamma_min": 0.5, "basis_policy": policy,
                 "maxiter": 4, "miniter": 1, "minls": 1, "maxls": 2,
                 "taper_outward": False, "eval_true_at_commit": False},
        func_full=lambda x, *a: quad(x))
    opt.optimize(np.array([1.0, 1.0]), band=0)
    assert modes == expected


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match="line_serch"):
        SteepestDescentOptimizer(func=lambda x: 0.0, bounds=[[0.0, 1.0]], options={"line_serch": "parabolic_slope"})
