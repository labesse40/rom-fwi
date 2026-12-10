"""Base minimizer: shared parabolic / escalation / Brent line searches."""
import numpy as np
from scipy import optimize

from .linesearch import parabolic_fit_slope, parabolic_fit_3pt


def check_options(options, known, owner):
    """Reject unknown option names (a misspelled option would otherwise be
    silently replaced by its default)."""
    unknown = sorted(set(options) - set(known))
    if unknown:
        raise ValueError(f"{owner}: unknown option(s) {unknown}; valid options are {sorted(known)}")


class Minimizer2D:
    """
    Class containing methods for the minimization of scalar function of one or more variables\
    This class is compatible with scipy.optimize methods

    See scipy.optimize documentation for an exhaustive list of parameters:
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html#scipy.optimize.minimize
    """
    def __init__(self, func, method="steepest_descent", jac=False, hess=None, hessp=None, bounds=None, constraints=(), tol=None, callback=None, options=None, parametrization="c"):
        """
        Parameters
        -----------
            func : callable
                Method returning the cost function value
                When jac is set to None, func can also be a method returning both the functionnal value and the gradient value (J, grad_j). Note that this option does not work with 'steepest_descent' due to
                optimizations call in the method
            method : str
                Optimization method to be used \
                Default is 'steepest descent'
            jac : callable, optional
                Method returning the gradient of the functional
            hess : callable, optional
                Method returning the hessian of the functionnal
            hessp : callable, optional
                Hessian of objective function times an arbitrary vector p. Only for Newton-CG, trust-ncg, trust-krylov, trust-constr. Only one of hessp or hess needs to be given. If hess is provided,
                then hessp will be ignored. hessp must compute the Hessian times an arbitrary vector.
            bounds : list, optional
                Bounds on variable. Sequence of (min, max) pairs for each element in x.
            constraints : {Constraint, dict} or list of {Constraint, dict}
                Constraints definition. Only for COBYLA, SLSQP and trust-constr.
                Constraints for `trust-constr` are defined as a single object or a list of objects specifying constraints to the optimization problem.
            tol : float, optional
                Tolerance for termination. When tol is specified, the selected minimization algorithm sets some relevant solver-specific tolerance(s) equal to tol.
                For detailed control, use solver-specific options.
            callback : callable, optional
                Called after each iteration. The signature is: 'callback(xk)', where xk is the current parameter vector. For `trust-constr` method, see the Scipy.optimize documentation
            options : dict, optional
                A dictionary of methods options. See the scipy.optimize documentation for all the different options for the different methods. Or see below for 'steepest_descent' options
        """
        self.func = func
        self.parametrization = parametrization
        self.method = method
        self.jac = jac
        self.hess = hess
        self.hessp = hessp
        self.bounds = bounds
        self.constraints = constraints
        self.tol = tol
        self.callback = callback
        self.options = options


    def optimize(self, x, args=(), band=0):
        """
        Call the optimization method

        Parameters:
        -----------
            x : array
                Current value of the variable to optimize
            args: tuple
                List of func and jac callables arguments
            band : int
                Index of the frequency band (for the logs)
        """
        if self.method == "steepest_descent":
            from .steepest import SteepestDescentOptimizer
            result = SteepestDescentOptimizer( self.func, self.jac, self.hess, self.hessp, self.bounds, self.constraints, self.tol, self.callback, self.options, parametrization=self.parametrization ).optimize( x, args, band )

        else:
            result = optimize.minimize(self.func,
                                       x,
                                       args=args,
                                       method=self.method,
                                       jac=self.jac,
                                       hess=self.hess,
                                       hessp=self.hessp,
                                       bounds=self.bounds,
                                       constraints=self.constraints,
                                       tol=self.tol,
                                       callback=self.callback,
                                       options=self.options)

        return result


    def _last_true_cost(self, default=None):
        """Full-order misfit at the current iterate, as reported by the
        objective (``true_cost`` provider), or ``default`` when unavailable."""
        provider = getattr(self, "true_cost", None)
        value = provider() if provider is not None else None
        return default if value is None else value

    # ------------------------------------------------------------------
    # Parabolic line search (the two standard strategies), shared by
    # the classic and ROM steepest-descent optimizers. Only the
    # evaluator differs: full-order forward for the classic optimizer
    # and the classic-prod iterations of the ROM workflow, cheap ROM
    # evaluation for the fused/current ROM iterations.
    # ------------------------------------------------------------------
    def parabolic_line_search(self, x, d, grad_j, J, evaluate):
        """Compact parabolic line search along d.

        evaluate(alpha) must return the cost of the step alpha along d
        (full-order forward at clip(x+alpha*d), or the ROM-parameter
        cost whose minimizer is then applied as a step along d).

        Strategy self.line_search:
          - "parabolic_slope": one probe (alpha1, J1) plus the free
            directional slope <d, grad_j> known from the gradient;
          - "parabolic3": two probes (alpha1, J1), (alpha2, J2); vertex
            of the parabola through them and (0, J).

        Returns (alpha_star, Jstar, xup) with xup = clip(x+alpha_star*d)
        when the fitted vertex is convex AND its own evaluation
        confirms a true decrease; returns None otherwise, and the
        caller falls back to the geometric search.

        Safeguards (each can only reject, never invent):
          - not a descent direction (<d, grad_j> >= 0): nothing to fit;
          - the curvature is a second difference: it is meaningful only
            when the quadratic contribution |J1 - J - alpha1*slope| =
            c*alpha1^2 rises above the rounding noise of J itself
            (~1e3 ulp(J)). A probe far below the true step scale (the
            1e-8 default alpha on a first iteration) yields a
            noise-dominated curvature: the probe escalates (x10, at
            most 6 times) until the contribution is resolvable;
          - non-convex fit (curvature <= 0) or a non-finite / negative
            vertex: rejected, geometric fallback -- a concave curve has
            no minimum to take;
          - the vertex is accepted only after evaluating it: a runaway
            vertex costs one evaluation and fails the decrease test
            (the model bounds are clipped anyway), it cannot corrupt
            the iteration.
        """
        slope = float(np.dot(d, grad_j))
        if not np.isfinite(slope) or slope >= 0.0:
            return None

        # Strategies "parabolic_escalate" / "parabolic_brent": escalation
        # first, refinement second -- the tiny-probe fitting below does
        # not apply to them.
        if self.line_search in ("parabolic_escalate", "parabolic_brent"):
            return self.parabolic_escalated_search(x, d, grad_j, J, evaluate)

        alpha1 = max(self.alpha, 1e-30)
        J1 = evaluate(alpha1)
        noise = 1e3 * np.finfo(float).eps * max(abs(J), 1.0)
        for _ in range(6):
            # quadratic contribution of the probe: resolvable above the
            # rounding noise of J, else the curvature estimate is noise
            if abs(J1 - J - alpha1 * slope) >= noise:
                break
            alpha1 *= 10.0
            J1 = evaluate(alpha1)

        if self.line_search == "parabolic_slope":
            alpha_star, ok = parabolic_fit_slope(J, slope, alpha1, J1)
        else:  # "parabolic3"
            alpha2 = alpha1 * self.p1
            J2 = evaluate(alpha2)
            alpha_star, ok = parabolic_fit_3pt(J, alpha1, J1, alpha2, J2)

        if not ok or not np.isfinite(alpha_star) or alpha_star <= 0.0:
            return None

        xup = np.clip(x + alpha_star * d, self.bounds[0][0], self.bounds[0][1])
        Jstar = evaluate(alpha_star)
        if not np.isfinite(Jstar) or Jstar >= J:
            return None

        return alpha_star, Jstar, xup


    def classic_prod_fallback(self, J, evaluate):
        """Geometric backtracking on the full-order evaluator, for a
        classic-prod iteration whose parabolic fit was unusable. At most
        self.max_classic_fallback halvings (each a full-order evaluation);
        returns the last evaluated (alpha, JT). The caller commits that
        pair, as the geometric line search also commits its last trial
        once maxls is reached -- honestly logged, never invented.
        """
        alpha_t = max(self.alpha, 1e-30)
        JT = J
        for _ in range(self.max_classic_fallback):
            JT = evaluate(alpha_t)
            if np.isfinite(JT) and JT < J:
                break
            alpha_t *= self.p2
        return alpha_t, JT


    def _bracket_by_escalation(self, evaluate, J, alpha0):
        """Bracket the minimum by geometric escalation of the probe.

        J is often flat near alpha=0 (typically the true step sits 3-4x
        beyond the initial probe and a parabola fitted inside the flat
        zone underestimates it ~2x). This probe
        grows alpha by self.escalate_factor while the cost decreases, at
        most self.max_escalate times, until it rises: the minimum then
        lies in the last interval.

        Returns (bracket, samples). samples is the increasing list of
        (alpha, J) evaluations acquired, starting with (0.0, J).
        bracket is (alpha_lo, alpha_hi) with J(alpha_lo) < J(0):
        the discrete minimum of the samples lies inside. bracket is
        None when not even one decreasing probe could be obtained
        (max_escalate == 0 or first probe unusable).
        """
        samples = [(0.0, J)]
        a_prev, J_prev = 0.0, J
        a = alpha0
        Ja = evaluate(a)
        if np.isfinite(Ja) and Ja >= J:
            # Contraction: the first probe
            # alpha0 -- the step committed at the previous iteration -- can
            # lie far beyond the minimum (the optimal step shrinks within a
            # band). Without this phase no bracket would be found and the
            # search would fall back to the geometric loop, which can commit
            # a step much shorter than its own best probe. Divide
            # the probe by escalate_factor until it decreases the cost: the
            # minimum is then bracketed by (0, a_c, factor*a_c).
            above = [(a, Ja)]
            for _ in range(self.max_escalate):
                a /= self.escalate_factor
                Ja = evaluate(a)
                if not np.isfinite(Ja):
                    break
                if Ja < J:
                    samples += [(a, Ja)] + sorted(above)
                    return (0.0, above[-1][0]), samples
                above.append((a, Ja))
            return None, samples + sorted(above)
        for i in range(self.max_escalate):
            if i > 0:
                Ja = evaluate(a)
            if not np.isfinite(Ja):
                break
            samples.append((a, Ja))
            if Ja >= J_prev:
                return (a_prev, a), samples
            a_prev, J_prev = a, Ja
            a *= self.escalate_factor
        if a_prev > 0.0:
            # Budget exhausted while still decreasing: the minimum is at
            # or beyond the last probe; the last interval is the best
            # bracket available and the vertex found inside it is
            # conservative (still a true decrease, never invented).
            return (a_prev, a_prev * self.escalate_factor), samples
        return None, samples


    def _parabolic_candidate(self, samples):
        """Vertex of the parabola through the three samples bracketing
        the best one (shifted frame, parabolic_fit_3pt). None when fewer
        than three samples, non-convex fit, or vertex outside the window
        of the three samples."""
        if len(samples) < 3:
            return None
        i = int(np.argmin([s[1] for s in samples]))
        if i == 0 or i == len(samples) - 1:
            i = max(1, min(i, len(samples) - 2))
        a0, J0 = samples[i - 1]
        a1, J1 = samples[i]
        a2, J2 = samples[i + 1]
        # parabolic_fit_3pt takes RAW cost values (it differences J1-J0
        # internally): passing deltas would double-subtract and skew the
        # vertex.
        alpha_star, ok = parabolic_fit_3pt(J0, a1 - a0, J1, a2 - a0, J2)
        if not ok:
            return None
        # parabolic_fit_3pt works in the frame shifted by a0: bring the
        # vertex back to the absolute alpha axis before the window test.
        alpha_star = a0 + alpha_star
        if not (a0 <= alpha_star <= a2):
            return None
        return alpha_star


    def _brent_refine(self, evaluate, samples):
        """Brent-style refinement of the bracketed minimum.

        Iterates on the three consecutive samples (a, b, c) bracketing
        the best: an inverse-parabola step through them when its vertex
        lies inside the bracket and moves b by at least half the
        bracketing interval's remaining width is not required -- but a
        golden-section step of the larger half replaces it whenever the
        parabola is unusable (non-convex, vertex outside). Terminates
        when the bracket width falls below self.brent_tol * b or the
        refinement budget (2 * max_escalate steps) is spent.

        The golden-section guard is what buys robustness over plain
        repeated parabolas: on a flat or noisy ROM curve the parabola
        degenerates and the dichotomic step still halves the interval,
        so the loop always makes progress toward the sampled minimum.

        Returns (alpha_star, Jstar) of the best EVALUATED sample -- the
        caller compares it against J(0).
        """
        samples = sorted(samples)
        # Bootstrap: the refinement works on three consecutive samples;
        # the escalation may legitimately stop with only two (first
        # probe already rising). Bisect the sampled interval once.
        while len(samples) < 3:
            a_mid = 0.5 * (samples[0][0] + samples[-1][0])
            Jm = evaluate(a_mid)
            if not np.isfinite(Jm):
                break
            samples.append((a_mid, Jm))
            samples.sort()
        for _ in range(2 * self.max_escalate):
            i = int(np.argmin([s[1] for s in samples]))
            i = max(1, min(i, len(samples) - 2))
            a, fa = samples[i - 1]
            b, fb = samples[i]
            c, fc = samples[i + 1]
            if (c - a) <= self.brent_tol * max(b, 1e-30):
                break
            # Ascending-alpha frame anchored at a: parabolic_fit_3pt
            # takes RAW values and its convexity flag is valid for
            # 0 < alpha1 < alpha2, so anchor at the LEFT bracket point
            # (not at b: b sits between a and c and would break the
            # ordering convention). The step is then measured from b.
            step, ok = parabolic_fit_3pt(fa, b - a, fb, c - a, fc)
            if ok and step is not None:
                step = (a + step) - b   # vertex relative to b
            # step is RELATIVE to b (shifted frame). The parabola is
            # used only when its vertex stays inside the bracket and
            # moves b by a non-negligible amount; otherwise a golden
            # step of the larger half replaces it (the dichotomic
            # guard: on degenerate or noisy data the interval still
            # halves, so the loop always makes progress).
            step_ok = (ok and step is not None
                      and abs(step) >= 0.1 * self.brent_tol * max(b, 1e-30)
                      and a < b + step < c
                      and abs(step) < 0.5 * (c - a))
            if step_ok:
                # Step at least 0.1*brent_tol*b in magnitude: the vertex
                # is a real move of b, not a numerically stationary
                # duplicate of it.
                a_next = b + step
            elif (c - b) > (b - a):
                a_next = b + 0.3819660112502101 * (c - b)
            else:
                a_next = b - 0.3819660112502101 * (b - a)
            Jn = evaluate(a_next)
            if not np.isfinite(Jn):
                break
            samples.append((a_next, Jn))
            samples.sort()
            # Prune to the seven samples around the current best: the
            # bracket must stay local for the three-point window to be
            # meaningful.
            if len(samples) > 7:
                i = int(np.argmin([s[1] for s in samples]))
                lo = max(0, i - 3)
                hi = min(len(samples), i + 4)
                samples = samples[lo:hi]
        return min(samples, key=lambda s: s[1])


    def parabolic_escalated_search(self, x, d, grad_j, J, evaluate):
        """Line search for the strategies "parabolic_escalate" and
        "parabolic_brent" (dispatched from parabolic_line_search).

        Phase 1, common: bracket the minimum by geometric escalation of
        the probe -- cheap ROM evaluations make this affordable exactly
        where a full-order probe (the classic full-order schemes) could
        not pay for more than one or two.

        Phase 2 "parabolic_escalate": a single inverse-parabola jump
        through the three bracketing samples, confirmed by evaluating
        the vertex; the best of (vertex, best escalated sample) wins.

        Phase 2 "parabolic_brent": _brent_refine -- inverse-parabola steps
        guarded by golden-section halves, until the bracket is tight.

        Returns (alpha_star, Jstar, xup) with xup = clip(x + alpha_star*d),
        only when Jstar is finite and strictly below J; None otherwise
        (the caller falls back to the geometric search).
        """
        slope = float(np.dot(d, grad_j))
        if not np.isfinite(slope) or slope >= 0.0:
            return None

        bracket, samples = self._bracket_by_escalation(evaluate, J,
                                                     max(self.alpha, 1e-30))
        if bracket is None:
            return None
        # No probe decreased the cost: the escalation bracketed [0,
        # alpha0] with its minimum at alpha=0. Nothing to gain -- do not
        # let the Brent refinement burn evaluations bisecting toward 0.
        if min(s[1] for s in samples) >= J:
            return None

        if self.line_search == "parabolic_brent":
            alpha_star, Jstar = self._brent_refine(evaluate, samples)
        else:
            a_best, JBest = min(samples, key=lambda s: s[1])
            a_cand = self._parabolic_candidate(samples)
            if a_cand is None:
                if JBest >= J:
                    return None
                alpha_star, Jstar = a_best, JBest
            else:
                JCand = evaluate(a_cand)
                if np.isfinite(JCand) and JCand <= JBest:
                    alpha_star, Jstar = a_cand, JCand
                elif JBest < J:
                    alpha_star, Jstar = a_best, JBest
                else:
                    return None

        if not np.isfinite(Jstar) or Jstar >= J:
            return None
        xup = np.clip(x + alpha_star * d, self.bounds[0][0], self.bounds[0][1])
        return alpha_star, Jstar, xup


    def _log_line_search(self, **kw):
        """Append one key=value line per FWI iteration to
        fwi_linesearch_metrics.txt (rank 0 only). Jtrue_k, the
        band-filtered full-order misfit at m_k returned by the gradient
        pass, is appended to every line of the iteration."""
        if getattr(self, "mpi_rank", 0) != 0:
            return
        kw.setdefault("Jtrue_k", getattr(self, "_JtrueK", None))
        kw.setdefault("slope_k", getattr(self, "_slope_k", None))
        with open("fwi_linesearch_metrics.txt", "a") as f:
            f.write(" ".join(f"{k}={v}" for k, v in kw.items()) + "\n")

    def _log_geometric_commit(self, iter, freq, iter_mode, gamma, alpha, J0, Jup, x, args):
        """Log a commit made by the geometric line-search loop
        (fwi_linesearch_metrics.txt, rank 0 only).

        The parabolic paths log at their own commit sites, but the
        geometric loop -- full-order evaluator on classic-prod
        iterations, ROM evaluator on fused/fallback ones -- had no
        logging of its own, so a geometric-only run would produce no
        per-iteration metrics file. Called at the loop's five commit
        sites. Jup is the probe value the geometric loop records (it
        is stale at the two sites that shrink alpha after the probe and
        recompute xup); Jtrue_commit is the honest full-order cost of
        the committed model and the metric to compare runs on.
        Parabolic-strategy fallback iterations therefore produce two lines
        (the fallback entry line with Jup=NA, then this commit line):
        the analysis keeps the LAST line of each iteration.
        """
        JtrueCommit = None
        if getattr(self, "eval_true_at_commit", False) and getattr(self, "func_full", None) is not None:
            JtrueCommit = self.func_full(x, *args)
        self._log_line_search(iter=iter, freq=freq, mode=iter_mode + "-geometric",
                            gamma_dir=gamma, alpha=alpha, J0=J0, Jup=Jup,
                            Jtrue_commit=JtrueCommit)
