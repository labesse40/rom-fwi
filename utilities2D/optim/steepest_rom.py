"""Steepest-descent FWI optimizer with reduced-order (MOR-TL) line searches."""
from mpi4py import MPI

import numpy as np

from .base import Minimizer2D, check_options
from .linesearch import parabolic_fit_3pt, sweep_argmin_and_convexity


class SteepestDescentOptimizerROM(Minimizer2D):
    OPTIONS = frozenset({"alpha", "brent_tol", "escalate_factor", "k1", "k2", "line_search", "max_escalate", "maxiter", "maxls", "miniter", "minls", "nb_cf_check", "p1", "p2", "wolfe_conditions", "alpha_sweep", "basis_direction", "basis_policy", "curvature_correction", "curv_probe_hi", "curv_probe_lo", "eval_true_at_commit", "frechet_order", "gamma_min", "iter_classic_prod", "max_classic_fallback", "plateau_check", "taper_outward"})

    def __init__(self, func, jac=False, hess=None, hessp=None, bounds=None, constraints=(), tol=None, callback=None, options=None,
                 func_full=None, true_cost=None, parametrization="c"):
        """
        Parameters
        -----------
            options:
                alpha: float, optional
                    Starting line search step
                    Default is 1e-8
                p1 : float, optional
                    Coefficient for line search step re-evaluation if the step is to low
                    Default is 1.5
                p2 : float, optional
                    Coefficient for line search step re-evaluation if the step is to large
                    Default is 0.5
                minls : int, optional
                    Minimum number of evaluations in line search
                    Default is 3
                maxls : int, optional
                    Maximum number of evaluations in line search
                    Default is the value of `minls` parameter
                maxiter : int, optional
                    Maximum number of iterations
                    Default is 10
                nbCfcheck : int, optional
                    Number of previous cost function evaluation to check if the functionnal decreases enough
                    Default is 5
                wolfe_conditions: bool, optional
                    Activate Wolfe conditions
                    Default is False
                k1 : float, optional
                    Coefficient for lower bound for wolfe conditions
                    Default is 0.2
                k2 : float, optional
                    Coefficient for upper bound for wolfe conditions
                    Default is 0.8
                line_search : str, optional
                    "geometric" (p1/p2 geometric ROM search, default),
                    "parabolic_slope" (one probe + the free directional
                    slope) or "parabolic3" (two probes, parabola through
                    3 points)
                basis_direction : str, optional
                    "current" (default, non-regressive: the basis is built
                    along d_k by the standalone Frechetsolver pass) or
                    "previous" (fused: the Taylor recurrence along
                    d_{k-1} is co-propagated with the gradient's forward,
                    which captures the whole basis; the standalone pass
                    disappears, L+3 -> L+2 full-order propagations per
                    shot). In "previous" mode the first iteration of
                    each frequency band runs a classic-prod parabolic
                    line search on full-order evaluations (no ROM basis:
                    the previous direction belongs to another band).
                frechet_order : int, optional
                    Taylor order L of the basis. Default 1. The value 0
                    selects the L=0 diagnostic (capture-only basis, free
                    in propagations, but its cost curve is constant in
                    alpha: the line search then runs classic-prod and the
                    sweep quantifies the loss).
                gamma_min : float, optional
                    Correlation threshold on
                    gamma_k = <d_{k-1}, d_k>/(|d_{k-1}||d_k|): below it a
                    fused iteration falls back to the full-order
                    classic-prod line search. Default 0.5 (to be
                    recalibrated on the gamma_k distribution measured on
                    a reference run).
                alpha_sweep : list of float, optional
                    Convexity/alpha-recovery diagnostic (fused/current
                    iterations with func_full): relative multipliers of
                    the chosen alpha at which the three curves (true cost
                    along d_k, true cost along the basis direction, ROM
                    cost) are sampled; the per-iteration metrics go to
                    alpha_convexity.txt. Default None (disabled).
                max_classic_fallback : int, optional
                    Cap on the geometric backtracking evaluations of a
                    classic-prod fallback. Default 3.
            func_full : callable, optional
                Full-order cost evaluator (x, *args) -> J, used by the
                classic-prod iterations and the sweeps. The ROM workflow
                passes utilities2D.forwardBackward.func2DFull. When None,
                classic-prod iterations degrade with a warning to the ROM
                line search.
        """
        super().__init__(func, "steepest_descent", jac, hess, hessp, bounds, constraints, tol, callback, options, parametrization)

        if options is None:
            options = {}
        check_options(options, self.OPTIONS, type(self).__name__)

        self.alpha = options.get("alpha", 1e-8)
        self.p1 = options.get("p1", 1.5)
        self.p2 = options.get("p2", 0.5)
        self.minls = options.get("minls", 3)
        self.maxls = options.get("maxls", self.minls)
        self.miniter = options.get("miniter", 1)
        self.maxiter = options.get("maxiter", 10)
        self.nb_cf_check = options.get("nb_cf_check", 5)
        # Plateau detector arming switch. The original stop lives INSIDE
        # the geometric line-search loop (two test sites): a probe Jup
        # within +/-5% of mean(check_j) sets success=1 and ends the
        # run/band. It can therefore stop a run early, including through
        # the fallback iterations of a parabolic strategy (the only
        # parabolic iterations that enter the geometric loop).
        # plateau_check=False disarms BOTH sites and falls back uniformly
        # to the plain accept-if-improvement rule (commit iff Jup < J,
        # else shrink alpha); default True keeps the original behaviour.
        self.plateau_check = options.get("plateau_check", True)
        self.wolfe_conditions = options.get("wolfe_conditions", False)
        self.k1 = options.get("k1", 0.2)
        self.k2 = options.get("k2", 0.8)
        self.line_search = options.get("line_search", "geometric")
        # Parameters of the "parabolic_escalate" / "parabolic_brent"
        # strategies (see the base class): ROM probes are cheap, so the
        # escalation budget can be generous; classic-prod iterations
        # pay full-order batches for their probes.
        self.escalate_factor = options.get("escalate_factor", 2.0)
        self.max_escalate = options.get("max_escalate", 12)
        self.brent_tol = options.get("brent_tol", 1e-2)
        self.basis_direction = options.get("basis_direction", "current")
        self.frechet_order = options.get("frechet_order", 1)
        self.gamma_min = options.get("gamma_min", 0.5)
        # "always" (default): in fused mode the basis is built at every
        # iteration but the first of a band, before gamma_k is known.
        # "persistence": build it at iteration k only if gamma_{k-1} >=
        # gamma_min (or gamma_{k-1} is unknown, i.e. k = 1 of a band). gamma_k
        # itself is still computed at every iteration from the gradients and
        # still gates the use of the basis, so a wrong prediction only costs
        # an unused basis or a full-order line search, never a wrong step.
        self.basis_policy = options.get("basis_policy", "always")
        self._gamma_prev = None  # gamma of the previous iteration of the band
        self.alpha_sweep = options.get("alpha_sweep", None)
        self.max_classic_fallback = options.get("max_classic_fallback", 3)
        # Line-search strategy FORCED on the classic-prod iterations only
        # (band starts, gamma fallback). "geometric"/"parabolic_slope"...
        # keep the previous behaviour; setting e.g. "parabolic_slope"
        # while line_search="parabolic_escalate" runs a PRUDENT full-order
        # line search at iter 0 -- the escalation there would take a
        # big step and collapse gamma_k for iteration 1 (gamma of order
        # 0.01-0.2 has been observed after an escalated iter 0),
        # defeating the fused scheme.
        self.iter_classic_prod = options.get("iter_classic_prod", self.line_search)
        # Curvature correction of the fused ROM step: the basis direction
        # is d_{k-1}, so the exact ROM minimizer alpha*_ROM is the
        # minimizer along the basis, not along d_k. Two variants:
        #   True  -- recalibration: the ROM line search finds its
        #            minimum, then ONE full-order probe at alpha_rom
        #            anchors the parabola tangent at alpha=0 (slope
        #            grad_j.d, exact for the tapered direction) on the true
        #            d_k curve; the vertex is the estimated minimizer of
        #            that curve. Budget: 1 forward on top of the gradient,
        #            as for the one-probe "parabolic_slope" search.
        #   "3pt" -- legacy three-point slope-free refit (probes at
        #            curv_probe_lo/curv_probe_hi x alpha_rom + vertex
        #            confirmation; 3 forwards).
        self.curvature_correction = options.get("curvature_correction", False)
        # Test-only instrumentation for cross-method convergence curves:
        # after EVERY committed iteration, evaluate the TRUE full-order
        # cost of the committed model and log it as Jtrue_commit.
        # Neither method measures its commit otherwise (the plain ROM
        # step commits at the ROM minimum, the recalibration at the
        # parabola vertex);
        # this gives comparable true-cost points per iteration. One
        # extra forward per iteration, IDENTICAL in every configuration,
        # never used for the step -- the trajectory is unchanged.
        self.eval_true_at_commit = options.get("eval_true_at_commit", False)
        # Zero out the descent components that point outside the model
        # bounds at cells already saturated there (see optimize()).
        # Disabling it keeps the raw direction, which is needed to compare
        # against a run without the taper.
        self.taper_outward = options.get("taper_outward", True)
        # When iter_classic_prod == "geometric", classic-prod iterations run
        # the FULL geometric backtracking (minls/maxls, p1/p2,
        # nb_cf_check window) on the full-order evaluator instead of the
        # short classic_prod_fallback. This reproduces the standard
        # full-order FWI line search (e.g. minls=10, maxls=20, geometric).
        self._geometric_evaluator = None
        # Placement of the two correction probes, relative to the exact
        # ROM vertex (three-point slope-free refit; see
        # _corrected_fused_step). Defaults bracket the ROM scale: the true
        # vertex typically sits at 1.0-4.0x alpha_ROM.
        self.curv_probe_lo = options.get("curv_probe_lo", 0.7)
        self.curv_probe_hi = options.get("curv_probe_hi", 1.5)
        self.mpi_rank = MPI.COMM_WORLD.Get_rank()
        self.func_full = func_full
        self.true_cost = true_cost
        self.d_prev = None  # normalized descent direction of the previous FWI iteration

        if self.maxls < self.minls:
            self.maxls = self.minls

        if self.maxiter < self.miniter:
            self.maxiter = self.miniter

        if self.basis_direction == "previous" and func_full is None:
            # The classic-prod iterations (band starts, gamma fallback,
            # L=0 diagnostic) have no ROM basis to search on: without a
            # full-order evaluator the scheme cannot run. Fail fast and
            # clearly rather than crash mid-run on a missing basis.
            raise ValueError("basis_direction='previous' requires the full-order "
                             "evaluator func_full (utilities2D.forwardBackward.func2DFull).")

        if self.alpha_sweep is not None and func_full is None:
            print("WARNING: alpha_sweep requires func_full; sweep disabled.", flush=True)
            self.alpha_sweep = None

    def optimize(self, x, args=(), band=0):
        """
        Optimize with steepest descent method

        Parameters
        -----------
            x : array
                Current value of the variable to optimize
            args: tuple
                List of func and jac callables arguments
        """
        self.band = band
        iter = 0
        Jup = 0
        success = 0
        check_j = np.zeros(self.nb_cf_check)
        model = self.parametrization

        print("\n\nStarting steepest descent optimization\n", flush=True)
        while iter < self.maxiter and not success:

            line_search_iteration = 0
            alpha = self.alpha
            # Reset per iteration: only a classic-prod iteration routed to
            # the full-order geometric search sets it, and it must never
            # leak into a ROM iteration.
            self._geometric_evaluator = None

            # ------------- iteration mode selection -------------
            # basis_direction="previous" (fused): for k >= 1 the basis is
            # built along d_{k-1} DURING the gradient's own forward
            # (basis_mode "fused"). At the first iteration of each
            # frequency band (optimize() is re-entered per band, so
            # iter == 0) the only available previous direction belongs
            # to the previous band -- not correlated -- so no ROM basis
            # is built at all (basis_mode "none") and the line search
            # runs on full-order parabolic evaluations, which also
            # re-initialises self.alpha on data at the new frequency.
            # The gamma_k safety net reuses that same full-order path
            # mid-band.
            if self.basis_direction == "previous":
                basis_mode = "none" if iter == 0 else "fused"
                if iter == 0:
                    self._gamma_prev = None
                if (basis_mode == "fused" and self.basis_policy == "persistence"
                        and self._gamma_prev is not None
                        and self._gamma_prev < self.gamma_min):
                    basis_mode = "none"  # predicted unusable: no basis built
            else:
                basis_mode = "current"
            # L=0 diagnostic (frechet_order=0): a basis without a tangent
            # has a cost curve constant in alpha, so no
            # valid reduced basis can exist -- degrade every iteration to
            # the plain "none" mode. This also keeps the GRADIENT on the
            # exact full-order path: gradient2DComputationROM only
            # disables the ROM machinery (solver_rom=False, order_frechet=0,
            # order_gs=-1) when basis_mode != "fused"; leaving "fused" here
            # would run the per-shot computations through the useless
            # capture-only branch.
            if self.frechet_order == 0:
                basis_mode = "none"
            # "none" (band start: no basis exists) runs classic-prod by
            # definition -- falling through to the ROM line search there
            # would read a basis that was never built. The gamma_k and
            # L=0 checks below can flip a "fused" iteration to
            # classic-prod as well.
            classicprod = (basis_mode == "none")

            if iter == 0:
                grad_j, d, J = self.jac( x, *args, compute_full_cf=True,
                                        basis_mode=basis_mode,
                                        frechet_order=self.frechet_order )
                check_j[0] = J

            elif basis_mode == "current":
                # J0 of the ROM line search: ROM misfit at alpha=0
                # (computed by the gradient routine on the new basis).
                grad_j, d, J = self.jac( x, *args, compute_full_cf=True,
                                        basis_mode=basis_mode,
                                        frechet_order=self.frechet_order )

            else:
                grad_j, d = self.jac( x, *args, basis_mode=basis_mode,
                                     frechet_order=self.frechet_order )
                # Band-filtered full-order misfit at m_k, free with the
                # gradient. (It used to be Jup, the misfit predicted by the
                # previous line search -- a ROM estimate after a ROM step.)
                J = self._last_true_cost(Jup)
            self._JtrueK = self._last_true_cost(None)

            if max(abs(d)) > 0:
                d = - d / max(abs(d))
            else:
                d = np.zeros_like(d)  # Set d to zero if all elements are zero

            # Freeze the components that point outside the model bounds at
            # cells already saturated there: np.clip holds those cells
            # fixed for every alpha>0, so their share of the directional
            # slope (which can reach ~25%) is never realized and
            # J(clip(x+alpha*d)) kinks at alpha=0. Zeroing them makes the
            # direction feasible -- the clipped curve is tangent to d.g
            # again, so slope-seeded fits receive an honest tangent. The
            # alpha-finding techniques themselves are untouched: they
            # operate on whatever direction they are given. Renormalize
            # to keep the max|d|=1 convention. taper_outward=False
            # (default True) turns it off, which separates the effect of
            # the taper from that of the line search when comparing with
            # a run that has no taper.
            if self.taper_outward:
                sat_out = (((x <= self.bounds[0][0]) & (d < 0.0))
                          | ((x >= self.bounds[0][1]) & (d > 0.0)))
                if sat_out.any():
                    d[sat_out] = 0.0
                    if max(abs(d)) > 0:
                        d = d / max(abs(d))

            # directional slope sigma_k = <grad J_k, d_k> (free with the gradient)
            self._slope_k = float(np.dot(d, grad_j))

            # gamma_k: correlation between consecutive descent directions
            # of the same band. This is the quantity the fused
            # approximation stands or falls on: the basis built along
            # d_{k-1} is used for a line search along d_k.
            gamma = None
            d_prev = self.d_prev
            if d_prev is not None:
                n_prev = np.linalg.norm(d_prev)
                n_now = np.linalg.norm(d)
                if n_prev > 0 and n_now > 0:
                    gamma = float(np.dot(d_prev, d) / (n_prev * n_now))
            self.d_prev = np.copy(d)
            # gamma at the first iteration of a band compares with the previous
            # band's direction: not a prediction for iteration 1, which builds.
            self._gamma_prev = gamma if iter > 0 else None

            if (basis_mode == "fused" and gamma is not None
                    and (gamma < self.gamma_min or self.frechet_order == 0)):
                # Either d_{k-1} is too weakly correlated with d_k
                # (gamma_k below threshold), or this is the L=0
                # diagnostic (a basis without a tangent has a cost curve
                # constant in alpha): the ROM curve cannot be trusted for
                # this line search -- fall back to full order.
                classicprod = True

            if self.mpi_rank == 0:
                with open("fullCostFunction.txt", "a") as f:
                    f.write(f"{iter} \t {str(J)}\n")

            iter_mode = "classicprod" if classicprod else basis_mode
            print(f"\nFWI iter {iter} - mode {iter_mode} - gamma {gamma} - Full cost function : {J}\n", flush=True)

            # ------------- classic-prod line search (full order) -------------
            if classicprod:
                def _evaluate_full_order(alph, x=x, d=d):
                    xup = np.clip(x + alph * d, self.bounds[0][0], self.bounds[0][1])
                    return self.func_full(xup, *args)

                result = None
                # Classic-prod iterations run the PRUDENT strategy forced
                # by iter_classic_prod (default: the global line_search).
                # parabolic_line_search dispatches on self.line_search, so
                # swap it for the duration of the call. With
                # line_search="parabolic_escalate" and
                # iter_classic_prod="parabolic_slope", iteration 0 takes a
                # small full-order step, preserving gamma_k for the
                # fused iteration 1 (an escalated iteration 0 can
                # collapse gamma to 0.01-0.2).
                _ls_main = self.line_search
                self.line_search = self.iter_classic_prod
                try:
                    if self.line_search in ("parabolic_slope", "parabolic3", "parabolic_escalate", "parabolic_brent"):
                        result = self.parabolic_line_search(x, d, grad_j, J, _evaluate_full_order)
                finally:
                    self.line_search = _ls_main

                if result is not None:
                    alpha_star, Jup, xup = result
                elif self.iter_classic_prod == "geometric":
                    # Standard full-order line search: fall through to
                    # the shared geometric backtracking below, with the
                    # FULL-ORDER evaluator in place of the ROM one. It
                    # honours minls/maxls/p1/p2 exactly as the base class
                    # does, so a run configured with e.g. minls=10,
                    # maxls=20 reproduces the standard FWI technique.
                    self._geometric_evaluator = _evaluate_full_order
                    alpha = self.alpha
                    line_search_iteration = 0
                    check_j[iter % self.nb_cf_check] = J
                else:
                    # Parabolic fit unusable (or "geometric" strategy):
                    # geometric backtracking on the same full-order
                    # evaluator.
                    alpha_star, Jup = self.classic_prod_fallback(J, _evaluate_full_order)
                    xup = np.clip(x + alpha_star * d, self.bounds[0][0], self.bounds[0][1])

                if self._geometric_evaluator is None:
                    self.alpha = alpha_star

                    if (self.alpha_sweep and basis_mode == "fused" and self.frechet_order == 0):
                        # L=0 diagnostic: measure the capture-only basis curve
                        # before committing the model.
                        self.alpha_convexity_sweep(x, d_prev, d, alpha_star, J, args, gamma, iter,
                                                 basis_mode + "-L0")

                    x = xup

                    if self.callback is not None:
                        self.callback( x )

                    JtrueCommit = None
                    if self.eval_true_at_commit and self.func_full is not None:
                        # Test-only: true cost of the committed model (the
                        # vertex of the one-probe parabola is otherwise
                        # never evaluated). Does not influence the step.
                        JtrueCommit = self.func_full(x, *args)

                    self._log_line_search(iter=iter, freq=band, mode=iter_mode,
                                        gamma_dir=gamma, alpha=alpha_star, J0=J, Jup=Jup,
                                        Jtrue_commit=JtrueCommit)

                    iter += 1
                    check_j[iter % self.nb_cf_check] = Jup

                    continue

            # ------------- ROM line search (basis built along d_k for
            # "current", along d_{k-1} for "fused") -------------
            if (self._geometric_evaluator is None
                    and self.line_search in ("parabolic_slope", "parabolic3", "parabolic_escalate", "parabolic_brent")):
                def _evaluate_rom(alph, x=x):
                    # ROM-parameter cost: the reduced solver applies the
                    # alpha shift along the direction baked into the
                    # basis. For "current" that direction IS d (exact);
                    # for "fused" it is d_{k-1} and only the minimizer
                    # is reused as a step along d -- the approximation
                    # that the sweep diagnostics and gamma_k quantify.
                    return self.func(x, *args, alpha=alph)

                if basis_mode == "fused":
                    # Compare the ROM probes with the ROM misfit at
                    # alpha=0 on the same basis, not with the full-order
                    # J_k: the reduced curve is offset from the full-order
                    # one by the reduction error, and mixing the two would
                    # accept or reject steps on that offset.
                    J = _evaluate_rom(0.0)

                result = self.parabolic_line_search(x, d, grad_j, J, _evaluate_rom)
                correction_suffix = ""
                if result is not None:
                    alpha_star, Jup, xup = result

                    if (self.curvature_correction and basis_mode == "fused"
                            and gamma is not None and self.func_full is not None):
                        # Direction-bias transport: the ROM minimum was
                        # found along the BASIS direction d_{k-1}; re-anchor
                        # the parabola on the TRUE d_k curve. Under the
                        # quadratic model the recalibrated vertex is
                        # algebraically the transported
                        # alpha*_dk = (c_basis/(gamma c_dk)) * alpha*_ROM
                        # -- no explicit multiplier constant needed.
                        corrected = self._corrected_fused_step(x, d, grad_j, J,
                                                              alpha_star, args)
                        if corrected is not None:
                            alpha_star, Jup, xup, correction_suffix = corrected
                        else:
                            correction_suffix = "-corrskipped"

                    self.alpha = alpha_star

                    if (self.alpha_sweep and basis_mode in ("fused", "current")):
                        # Convexity / alpha-recovery measurement around
                        # m_k, before the model moves.
                        self.alpha_convexity_sweep(x, d_prev if basis_mode == "fused" else d,
                                                 d, alpha_star, J, args, gamma, iter,
                                                 basis_mode)

                    x = xup

                    if self.callback is not None:
                        self.callback( x )

                    JtrueCommit = None
                    if self.eval_true_at_commit and self.func_full is not None:
                        # Test-only: true cost of the committed model
                        # (the ROM minimum is otherwise never evaluated
                        # full-order mid-band). Does not influence the
                        # step.
                        JtrueCommit = self.func_full(x, *args)

                    self._log_line_search(iter=iter, freq=band,
                                        mode=basis_mode + "-" + self.line_search + correction_suffix,
                                        gamma_dir=gamma, alpha=alpha_star, J0=J, Jup=Jup,
                                        Jtrue_commit=JtrueCommit)

                    iter += 1
                    check_j[iter % self.nb_cf_check] = Jup

                    continue

                self._log_line_search(iter=iter, freq=band,
                                    mode=basis_mode + "-" + self.line_search + "-fallback",
                                    gamma_dir=gamma, alpha=self.alpha, J0=J, Jup="NA")
                print("Parabolic fit unusable; falling back to the geometric ROM line search.", flush=True)

            while True:
                print(f"Line search iteration {line_search_iteration} - alpha = {alpha}", flush=True)
                xup = x + alpha * d[:]
                # Constraining model to bounds
                imin = np.where( xup < self.bounds[0][0] )[0]
                imax = np.where( xup > self.bounds[0][1] )[0]
                xup[imin] = self.bounds[0][0]
                xup[imax] = self.bounds[0][1]
                
                #x[imin] = self.bounds[0][0] - alpha * d[imin]
                #x[imax] = self.bounds[0][1] - alpha * d[imax]
                #np.clip(xup, self.bounds[0][0], self.bounds[0][1], out=xup)
                
                if model == "1/c2":
                    print(f"Maximum velocity: {np.sqrt(1/np.max(xup))}", flush=True)
                    print(f"Minimum velocity: {np.sqrt(1/np.min(xup))}", flush=True)
                elif model == "1/c":
                    print(f"Maximum velocity: {1/np.max(xup)}", flush=True)
                    print(f"Minimum velocity: {1/np.min(xup)}", flush=True)
                else:
                    print(f"Maximum velocity: {np.max(xup)}", flush=True)
                    print(f"Minimum velocity: {np.min(xup)}", flush=True)


                # Check if model perturbation is significant (avoid local minimum).
                # Using 1e7. This controls the accuracy, 1e12 provides low accuracy,
                # 1e7 moderate, and 10 extremely high (scipy Notes).
                epsmch = np.finfo(float).eps
                factr = 1e7*epsmch
                # This condition will need to be improved cause it only applies for the acoustic case
                if (
                    (model == "c" and (((x - xup) / max(np.max(abs(x)), np.max(abs(xup)), 1)) <= factr).all())
                    or (model == "1/c" and (((1 / x - 1 / xup) / max(np.max(abs(1 / x)), np.max(abs(1 / xup)), 1)) <= factr).all())
                    or (model == "1/c2" and (((np.sqrt(1 / x) - np.sqrt(1 / xup)) / max(np.max(abs(np.sqrt(1 / x))), np.max(abs(np.sqrt(1 / xup))), 1)) <= factr).all())
                ):
                    print( "*"*50, flush=True )
                    print("WARNING: model perturbation is too small, stopping.", flush=True)

                    success = 1

                    break

                #np.clip(x, self.bounds[0][0] - alpha * d, self.bounds[0][1] - alpha * d, out=x)
                if self._geometric_evaluator is not None:
                    # Full-order classic-prod search: same algorithm, same
                    # bookkeeping, full-order evaluator. The closure takes
                    # the SCALAR alpha and builds clip(x+alpha*d) itself;
                    # passing the trial model here instead would evaluate
                    # the meaningless J(clip(x + xup*d)) and freeze the
                    # search on a constant value.
                    Jup = self._geometric_evaluator(alpha)
                else:
                    Jup = self.func( x, *args, alpha=alpha )

                if line_search_iteration < self.minls and line_search_iteration < self.maxls:
                    # Adapt alpha depending on Jup and J values
                    if Jup >= J:
                        # Lower alpha
                        alpha *= self.p2

                    else:
                        # Increase alpha
                        alpha *= self.p1

                    line_search_iteration += 1

                # Min and max number of linesearch iter reached (only when minls == maxls)
                elif line_search_iteration == self.minls and line_search_iteration == self.maxls:
                    line_search_iteration += 1

                    print( "*"*50, flush=True )
                    print( f"FWI iteration {iter} - Max number of linesearch iterations reached \n Last {self.nb_cf_check} full cost functions computed : {check_j}\n", flush=True )

                    if not (self.plateau_check and all( check_j )):
                        if Jup >= J:
                            alpha *= 0.1 * self.p2**self.maxls
                            xup = x + alpha * d

                            # Constraining model to bounds
                            xup = np.clip(xup, self.bounds[0][0], self.bounds[0][1])

                        x = xup

                        if self.callback is not None:
                            self.callback( x )

                        self._log_geometric_commit(iter, band, iter_mode, gamma, alpha, J, Jup, x, args)

                        iter += 1
                        check_j[iter % self.nb_cf_check] = Jup

                        break

                    # If check_j is completely filled
                    else:
                        mean = np.mean( check_j )
                        # Change the frequency regardless of the value of Jup
                        # If Jup has increased, keep last model, otherwise update model
                        if Jup >= 0.95 * mean:
                            success = 1

                            break

                        else:
                            x = xup

                            if self.callback is not None:
                                self.callback( x )

                            self._log_geometric_commit(iter, band, iter_mode, gamma, alpha, J, Jup, x, args)

                            iter += 1
                            check_j[iter % self.nb_cf_check] = Jup

                            break

                # Minimum number of linesearch iterations reached
                elif line_search_iteration >= self.minls and line_search_iteration < self.maxls:
                    line_search_iteration += 1

                    if not (self.plateau_check and all( check_j )):
                        if Jup < J:
                            x = xup

                            if self.callback is not None:
                                self.callback(x)

                            self._log_geometric_commit(iter, band, iter_mode, gamma, alpha, J, Jup, x, args)

                            iter += 1
                            check_j[iter % self.nb_cf_check] = Jup

                            break

                        else:
                            alpha *= self.p2

                    else:
                        mean = np.mean( check_j )

                        if Jup >= 0.95 * mean and Jup <= 1.05 * mean:
                            success = 1

                            break

                        elif Jup < 0.95 * mean:
                            x = xup

                            if self.callback is not None:
                                self.callback(x)

                            self._log_geometric_commit(iter, band, iter_mode, gamma, alpha, J, Jup, x, args)

                            iter += 1
                            check_j[iter % self.nb_cf_check] = Jup

                            break

                        else:
                            alpha *= self.p2

                elif line_search_iteration >= self.maxls:
                    alpha *= 0.1 * self.p2**self.maxls

                    xup = x + alpha * d

                    # Constraining to bounds
                    xup = np.clip(xup, self.bounds[0][0], self.bounds[0][1])

                    x = xup

                    if self.callback is not None:
                        self.callback( x )

                    self._log_geometric_commit(iter, band, iter_mode, gamma, alpha, J, Jup, x, args)

                    iter += 1
                    check_j[iter % self.nb_cf_check] = Jup

                    break

                # Extra criteria to avoid dwelling on a local minimum
                if np.abs(Jup - J) < 1e-8:
                    print( "*"*50, flush=True )
                    print("Cost function does not change, stopping optimization.", flush=True)

                    success = 1

                    break

            # Ensure a minimum amount of iterations
            if iter < self.miniter:
                if success:
                    success = 0
                    iter += 1

        return x



    def _corrected_fused_step(self, x, d, grad_j, J, alpha_rom, args):
        """Recalibration of the fused step: the ROM line search finds the
        minimum of the reduced curve; ONE full-order probe at that minimum then re-anchors the parabola
        on the true d_k curve, and its vertex is the corrected alpha.

        The exact ROM minimizer alpha_rom is the best available estimate of
        the step SCALE, but it minimizes along the BASIS direction
        d_{k-1} (diagnostic sweeps typically find the true d_k minimum
        around 2x alpha_rom, shift_rel=0.5). The recalibration places a
        single full-order probe AT that estimate,

            J1 = J(clip(x + alpha_rom * d)),

        and fits the parabola tangent at alpha=0 -- slope s = grad_j.d,
        exact for the tapered direction (cells held at a model bound with
        d pointing outward were zeroed out of d, so the clipped curve
        starts tangent to d.grad_j) -- through
        (alpha_rom, J1):

            c = 2 (J1 - J - s alpha_rom) / alpha_rom**2,  alpha* = -s / c.

        For a quadratic true curve this recovers the exact minimizer of
        the d_k curve: the direction bias is transported away with no
        explicit multiplier constant.

        Budget: exactly ONE full-order forward on top of the gradient --
        the same per-iteration budget as the one-probe "parabolic_slope"
        search. Like that search, the vertex is committed WITHOUT a
        confirmation evaluation:
        Jup is the parabola's PREDICTED minimum J - s^2/(2c); the next
        band's J0 (true, full order) measures the commit.

        Returns (alpha_star, Jup, xup, suffix):
          ("-corr-recal")  vertex committed, Jup = predicted value;
          ("-corr-rom")    parabola unusable (c <= 0, non-finite or
                           non-positive vertex): the probe has already
                           bought the TRUE cost of the ROM step, so that
                           step is committed with the measured J1;
          None             no descent slope (s >= 0) or unusable alpha_rom:
                           the caller keeps the plain ROM step.
        """
        if self.curvature_correction == "3pt":
            res = self._corrected_fused_step_3pt(x, d, grad_j, J, alpha_rom, args)
            if res is None:
                return None
            a, js, xu = res
            return a, js, xu, "-corr3pt"

        s = float(np.dot(grad_j, d))
        if not np.isfinite(s) or s >= 0.0:
            return None
        if not np.isfinite(alpha_rom) or alpha_rom <= 0.0:
            return None
        xrom = np.clip(x + alpha_rom * d, self.bounds[0][0], self.bounds[0][1])
        J1 = self.func_full(xrom, *args)
        if not np.isfinite(J1):
            return None
        c = 2.0 * (J1 - J - s * alpha_rom) / (alpha_rom ** 2)
        if np.isfinite(c) and c > 0.0:
            alpha_star = -s / c
            if np.isfinite(alpha_star) and alpha_star > 0.0:
                xup = np.clip(x + alpha_star * d,
                              self.bounds[0][0], self.bounds[0][1])
                Jpred = J - (s * s) / (2.0 * c)
                return alpha_star, Jpred, xup, "-corr-recal"
        return alpha_rom, J1, xrom, "-corr-rom"

    def _corrected_fused_step_3pt(self, x, d, grad_j, J, alpha_rom, args):
        """LEGACY THREE-POINT full-order parabolic refit of the fused
        step, seeded at the ROM vertex scale.

        The exact ROM minimizer alpha_rom is the best available estimate of
        the step SCALE, but it is the minimizer along the BASIS direction
        d_{k-1}, short by the direction bias (typically 1.0-4.0x). The
        corrected step is the vertex of the parabola through
        (0, J) and two full-order probes bracketing the ROM scale:
        curv_probe_lo * alpha_rom and curv_probe_hi * alpha_rom -- the exact
        evaluation budget of the three-point "parabolic3" technique.

        Deliberately SLOPE-FREE: the free directional
        slope d.grad_j IS the exact tangent of the unclipped pipeline
        (verified to 9% against a 1e-12 chord), but J(clip(x+alpha d))
        departs from it immediately -- cells already at a model bound
        with d pointing outward stay frozen for every alpha>0 (up to
        ~25% of the slope), and the chord flattens within a decade of
        alpha=0. A parabola seeded by that tangent systematically
        undershoots the vertex; three points AT THE STEP SCALE
        measure the curve where the step is actually taken.

        grad_j is kept in the signature for call-site stability and is
        deliberately unused.

        The vertex is CONFIRMED by its own full-order evaluation before
        anything is committed -- a runaway vertex costs one evaluation
        and is rejected.

        Returns (alpha_star, Jstar, xup), or None when the refit is
        unusable (non-convex, non-finite or non-decreasing vertex) --
        the caller then keeps the plain ROM step.
        """
        def _eval_full(alph, x=x, d=d):
            xup = np.clip(x + alph * d, self.bounds[0][0], self.bounds[0][1])
            return self.func_full(xup, *args)

        a_lo = self.curv_probe_lo * alpha_rom
        a_hi = self.curv_probe_hi * alpha_rom
        if not (np.isfinite(a_lo) and np.isfinite(a_hi)) or a_lo <= 0.0 or a_hi <= a_lo:
            return None
        J1 = _eval_full(a_lo)
        J2 = _eval_full(a_hi)
        alpha_star, ok = parabolic_fit_3pt(J, a_lo, J1, a_hi, J2)
        if not ok or not np.isfinite(alpha_star) or alpha_star <= 0.0:
            return None
        xup = np.clip(x + alpha_star * d, self.bounds[0][0], self.bounds[0][1])
        Jstar = _eval_full(alpha_star)
        if not np.isfinite(Jstar) or Jstar >= J:
            return None
        return alpha_star, Jstar, xup

    def alpha_convexity_sweep(self, x, d_basis, d_search, alpha_ref, J0, args, gamma, iter, basis_mode):
        """Convexity / alpha-recovery diagnostic around m_k -- the check
        the fused approximation must pass, measured rather than assumed.

        For each relative multiplier r in self.alpha_sweep (sorted), at
        alpha = r * alpha_ref, evaluate three curves:
          1. Jtrue_dk    -- full-order cost at clip(x + alpha*d_search):
             the curve the line search wants to minimize;
          2. Jtrue_basis -- full-order cost at clip(x + alpha*d_basis):
             the curve the basis actually represents (d_basis == d_search
             in "current" mode, d_{k-1} in "fused");
          3. Jrom        -- the ROM-parameter cost the line search sees.
        Writes one key=value line per iteration to alpha_convexity.txt:
          alpha_star_*    : discrete argmin of each curve over the sweep;
          rom_fidelity_rel = |alpha_star_rom - alpha_star_basis| / |alpha_star_basis|
                           (ROM error, independent of the direction shift);
          shift_rel       = |alpha_star_basis - alpha_star_dk| / |alpha_star_dk|
                           (price of the d_{k-1} -> d_k shift);
          alpha_star_rel = |alpha_chosen - alpha_star_dk| / |alpha_star_dk|
                           (end to end: was the chosen alpha the right one);
          convex_*        : 1 when the parabola bracketing that curve's
                           minimum is convex;
          J_true_at_alpha / J_true_decrease : true cost at the chosen
                           alpha, and whether it truly decreases J0.
        Correlating alpha_star_rel and shift_rel with gamma_dir across
        iterations is the verdict on the fused scheme.
        """
        rels = sorted(set(float(r) for r in self.alpha_sweep))
        alphas = [r * alpha_ref for r in rels]
        j_tdk, j_tb, j_rom = [], [], []
        for a in alphas:
            j_tdk.append(self.func_full(np.clip(x + a * d_search,
                                             self.bounds[0][0], self.bounds[0][1]), *args))
            if d_basis is d_search:  # "current" mode: same curve, no second evaluation
                j_tb.append(j_tdk[-1])
            else:
                j_tb.append(self.func_full(np.clip(x + a * d_basis,
                                                self.bounds[0][0], self.bounds[0][1]), *args))
            j_rom.append(self.func(x, *args, alpha=a))

        star_tdk, conv_tdk = sweep_argmin_and_convexity(alphas, j_tdk)
        star_tb, conv_tb = sweep_argmin_and_convexity(alphas, j_tb)
        star_rom, conv_rom = sweep_argmin_and_convexity(alphas, j_rom)

        # True cost at the chosen alpha (r = 1 in the sweep by
        # convention; fall back to the first sample otherwise).
        i_one = 0
        for i, a in enumerate(alphas):
            if a == alpha_ref:
                i_one = i
                break
        j_true_at_alpha = j_tdk[i_one]

        def _rel(a, b):
            if a is None or b is None or b == 0:
                return None
            return abs(a - b) / abs(b)

        if self.mpi_rank == 0:
            with open("alpha_convexity.txt", "a") as f:
                f.write(" ".join([
                    f"iter={iter}",
                    f"freq={self.band}",
                    f"mode={basis_mode}",
                    f"gamma_dir={gamma}",
                    f"alpha_chosen={alpha_ref}",
                    f"alpha_star_dk={star_tdk}",
                    f"alpha_star_basis={star_tb}",
                    f"alpha_star_rom={star_rom}",
                    f"rom_fidelity_rel={_rel(star_rom, star_tb)}",
                    f"shift_rel={_rel(star_tb, star_tdk)}",
                    f"alpha_star_rel={_rel(alpha_ref, star_tdk)}",
                    f"convex_dk={conv_tdk}",
                    f"convex_basis={conv_tb}",
                    f"convex_rom={conv_rom}",
                    f"J0={J0}",
                    f"J_true_at_alpha={j_true_at_alpha}",
                    f"J_true_decrease={1 if j_true_at_alpha < J0 else 0}",
                    # raw curves, for off-line line-search replays
                    f"slope_k={self._slope_k}",
                    "alphas=" + ",".join(f"{v:.9e}" for v in alphas),
                    "J_dk=" + ",".join(f"{v:.12e}" for v in j_tdk),
                    "J_rom=" + ",".join(f"{v:.12e}" for v in j_rom),
                ]) + "\n")

        # Collective: every rank agrees the sweep is done before the
        # model is committed.
        MPI.COMM_WORLD.Barrier()


    def WolfeConditions(self, J, Jup, d, grad_j):
        """
        Check Wolfe conditions

        Parameters
        -----------
            J : float
                Value of the cost function
            Jup : float
                Value of the cost function for perturbed model
            d : array
                Descent direction

        Returns
        --------
            bool :
                0 if conditions not verified, 1 otherwise
        """
        success_armijo = self.armijo_condition(J, Jup, d, grad_j)

        if success_armijo:
            success_goldstein = self.goldstein_condition(J, Jup, d, grad_j)

            if success_goldstein:
                return 1
            else:
                self.alpha *= self.p1
                return 0
        else:
            self.alpha *= self.p2
            return 0


    def armijo_condition(self, J, Jm, d, grad_j):
        """
        Check Armijo condition

        Parameters
        ----------
            J : float
                Value of the cost function
            Jm : float
                Value of the cost function for perturbed model
            d : array
                Descent direction
            grad_j : array
                Gradient of the cost function

        Returns
        --------
            success : bool
                0 if test fails, 1 if it passes
        """
        success = (Jm <= J + self.k1 * self.alpha * np.dot(d, grad_j))

        return success


    def goldstein_condition(self, J, Jm, d, grad_j):
        """
        Check Goldstein condition

       Parameters
        ----------
            J : float
                Value of the cost function
            Jm : float
                Value of the cost function for perturbed model
            d : array
                Descent direction
            grad_j : array
                Gradient of the cost function

        Returns
        --------
            success : bool
                0 if test fails, 1 if it passes
        """
        success = (Jm >= J + self.k2 * self.alpha * np.dot(d, grad_j))

        return success
