"""Subspace (multi-direction) FWI optimizer."""
from mpi4py import MPI

import numpy as np

from .base import Minimizer2D, check_options
from .linesearch import quadratic_fit_nd, composite_design, pr_plus_beta


class SubspaceOptimizer(Minimizer2D):
    """Search in a subspace of descent directions instead of a line.

    At iteration k the search space is span(p_k, s_{k-1}, ..., s_{k-n+1}),
    p_k the (normalized, tapered) negative gradient and s_j the previous
    steps of the band, normalized max|s_j| = 1; directions nearly collinear
    with the ones already kept are dropped. The step is
    x_{k+1} = clip(x_k + sum_i a_i d_i). Variants (option "subspace"):

      "rom"  -- the coefficients minimize the reduced misfit: one Frechet
                pass builds a basis with one tangent per direction
                (build_basis), an escalated bracketing along p_k gives a
                starting point, then quadratic fits on composite designs
                of reduced probes and Newton steps refine it.
      "full" -- full-order quadratic model with the free value J_k and
                slopes <grad J_k, d_i>: n(n+1)/2 probes give the Hessian,
                plus one evaluation of the Newton point (n=2: 4 forwards).
                n=1 is the standard one-probe parabola.
      "cg"   -- nonlinear conjugate gradient (Polak-Ribiere+, restart when
                not a descent direction) with the line search
                self.line_search on the full-order evaluator.

    Directions of a band are forgotten at the next band (optimize() is
    called once per band).
    """

    OPTIONS = frozenset({"alpha", "brent_tol", "escalate_factor", "line_search", "max_classic_fallback", "max_cos", "max_escalate", "maxiter", "n_directions", "p1", "p2", "subspace", "subspace_rounds", "taper_outward"})

    def __init__(self, func, jac=False, bounds=None, callback=None, options=None,
                 func_full=None, build_basis=None, true_cost=None, parametrization="c"):
        super().__init__(func, method="subspace", jac=jac, bounds=bounds, callback=callback, options=options,
                         parametrization=parametrization)
        options = options or {}
        check_options(options, self.OPTIONS, type(self).__name__)
        self.func_full = func_full
        self.true_cost = true_cost
        self.build_basis = build_basis
        self.variant = options.get("subspace", "rom")
        self.n_directions = int(options.get("n_directions", 3 if self.variant == "rom" else 2))
        self.maxiter = options.get("maxiter", 20)
        self.alpha = options.get("alpha", 1e-8)
        self.line_search = options.get("line_search", "parabolic_escalate" if self.variant == "rom" else "parabolic_slope")
        self.p1 = options.get("p1", 1.5)
        self.p2 = options.get("p2", 0.5)
        self.max_classic_fallback = options.get("max_classic_fallback", 3)
        self.escalate_factor = options.get("escalate_factor", 2.0)
        self.max_escalate = options.get("max_escalate", 8)
        self.brent_tol = options.get("brent_tol", 1e-2)
        self.rounds = int(options.get("subspace_rounds", 2))
        self.max_cos = options.get("max_cos", 0.98)
        self.taper_outward = options.get("taper_outward", True)
        self.mpi_rank = MPI.COMM_WORLD.Get_rank()
        self._steps = []
        self._cg_dir = None
        self._g_prev = None
        self._p_prev = None
        if self.variant in ("rom", "full") and func_full is None and self.variant == "full":
            raise ValueError("subspace='full' requires func_full.")
        if self.variant == "rom" and build_basis is None:
            raise ValueError("subspace='rom' requires build_basis.")

    # ------------------------------------------------------------------
    def _taper(self, x, d):
        if self.taper_outward:
            sat = (((x <= self.bounds[0][0]) & (d < 0.0)) | ((x >= self.bounds[0][1]) & (d > 0.0)))
            if sat.any():
                d = d.copy()
                d[sat] = 0.0
        m = np.max(np.abs(d)) if d.size else 0.0
        return d / m if m > 0 else None

    def _directions(self, x, p):
        """[p] + previous steps, tapered, max-abs normalized, without
        near-collinear vectors (Euclidean cosine > max_cos with the span of
        the kept ones)."""
        dirs = [p]
        Q = [p / np.linalg.norm(p)]
        for s in self._steps[: self.n_directions - 1]:
            d = self._taper(x, s)
            if d is None:
                continue
            r = d / np.linalg.norm(d)
            for q in Q:
                r = r - np.dot(q, r) * q
            if np.linalg.norm(r) < np.sqrt(1.0 - self.max_cos ** 2):
                continue
            dirs.append(d)
            Q.append(r / np.linalg.norm(r))
        return dirs

    def _point(self, x, D, a):
        return np.clip(x + D @ np.asarray(a, dtype=np.float64), self.bounds[0][0], self.bounds[0][1])

    # ------------------------------------------------------------------
    def _full_subspace(self, x, D, slopes, J, args):
        """Full-order quadratic model: J, slopes free; returns (a, Jup, nEval)."""
        n = D.shape[1]
        count = [0]

        def eval_f(a):
            count[0] += 1
            return self.func_full(self._point(x, D, a), *args)
        h = np.empty(n)
        h[0] = max(self.alpha, 1e-30)
        tau = getattr(self, "_last_tau", None) or h[0]
        h[1:] = 0.5 * tau
        noise = 1e3 * np.finfo(float).eps * max(abs(J), 1.0)
        probes = []
        Hd = np.zeros(n)
        for i in range(n):
            for _ in range(7):
                e = np.zeros(n); e[i] = h[i]
                Ji = eval_f(e)
                if abs(Ji - J - slopes[i] * h[i]) >= noise:
                    break
                h[i] *= 10.0
            probes.append((e, Ji))
            Hd[i] = 2.0 * (Ji - J - slopes[i] * h[i]) / h[i] ** 2
        H = np.diag(Hd)
        for i in range(n):
            for j in range(i + 1, n):
                e = np.zeros(n); e[i] = h[i]; e[j] = h[j]
                Jij = eval_f(e)
                probes.append((e, Jij))
                H[i, j] = H[j, i] = (Jij - J - slopes[i] * h[i] - slopes[j] * h[j]
                                     - 0.5 * Hd[i] * h[i] ** 2 - 0.5 * Hd[j] * h[j] ** 2) / (h[i] * h[j])
        cand = None
        if np.all(np.isfinite(H)) and np.all(np.linalg.eigvalsh(H) > 0):
            cand = -np.linalg.solve(H, slopes)
        elif Hd[0] > 0:
            cand = np.zeros(n); cand[0] = -slopes[0] / Hd[0]
        if cand is not None and np.all(np.isfinite(cand)):
            cand = np.clip(cand, -20 * np.abs(h), 20 * np.abs(h))
            probes.append((cand, eval_f(cand)))
        a, Jup = min(probes, key=lambda t: t[1])
        if not np.isfinite(Jup) or Jup >= J:
            alpha_t, Jup = self.classic_prod_fallback(J, lambda al: eval_f(np.r_[al, np.zeros(n - 1)]))
            a = np.zeros(n); a[0] = alpha_t
        return np.asarray(a, dtype=np.float64), Jup, count[0]

    def _rom_subspace(self, x, D, grad_j, args):
        """Reduced-model search; returns (a, Jup, J0rom, n_rom)."""
        n = D.shape[1]
        count = [0]

        def eval_r(a):
            count[0] += 1
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            return self.func(x, *args, alpha=(a if n > 1 else float(a[0])))

        R0 = eval_r(np.zeros(n))
        e1 = lambda al: np.r_[al, np.zeros(n - 1)]
        res = self.parabolic_escalated_search(x, D[:, 0], grad_j, R0, lambda al: eval_r(e1(al)))
        if res is not None:
            alpha1, Jc, _ = res
        else:
            alpha1, Jc = self.classic_prod_fallback(R0, lambda al: eval_r(e1(al)))
        self.alpha = alpha1
        center = e1(alpha1)
        # the zero step is the reference, never a candidate: a failed
        # search commits its best trial, as the line-search fallbacks do
        pts, vals = [center], [Jc]
        if n > 1 and np.isfinite(Jc) and alpha1 > 0:
            h = np.full(n, 0.5 * alpha1)
            for _ in range(self.rounds):
                # fit in the scaled coordinates u = (a - center) / h
                U = composite_design(np.zeros(n), np.ones(n))
                dv = [Jc] + [eval_r(center + h * u) for u in U[1:]]
                pts += [center + h * u for u in U[1:]]; vals += dv[1:]
                _, g, H = quadratic_fit_nd(U, dv)
                if not (np.all(np.isfinite(H)) and np.all(np.linalg.eigvalsh(H) > 0)):
                    break
                u = np.clip(-np.linalg.solve(H, g), -4.0, 4.0)
                cand = center + h * u
                pts.append(cand); vals.append(eval_r(cand))
                k = int(np.nanargmin(vals))
                new_center, Jc = pts[k], vals[k]
                h = np.maximum(0.5 * np.abs(new_center - center), 0.25 * h)
                center = new_center
        k = int(np.nanargmin(vals))
        return np.asarray(pts[k], dtype=np.float64), vals[k], R0, count[0]

    # ------------------------------------------------------------------
    def optimize(self, x, args=(), band=0):
        self._steps, self._cg_dir, self._g_prev, self._p_prev = [], None, None, None
        x = np.array(x, dtype=np.float64)
        print(f"\n\nStarting subspace optimization ({self.variant})\n", flush=True)
        for it in range(self.maxiter):
            grad_j, dir_j, J = self.jac(x, *args, compute_full_cf=True, basis_mode="none", frechet_order=0)
            self._JtrueK = self._last_true_cost(J)
            g = np.asarray(dir_j, dtype=np.float64)
            p = self._taper(x, -g)
            if p is None:
                print("Zero descent direction: stopping the band.", flush=True)
                break
            gamma = None
            if self._p_prev is not None:
                gamma = float(np.dot(p, self._p_prev) / (np.linalg.norm(p) * np.linalg.norm(self._p_prev)))
            self._p_prev = p
            self._slope_k = float(np.dot(p, grad_j))
            n_full = n_rom = 0
            J0log = J

            if self.variant == "cg":
                Dk = -g
                if self._cg_dir is not None and self._g_prev is not None:
                    Dk = -g + pr_plus_beta(g, self._g_prev) * self._cg_dir
                    if np.dot(Dk, g) >= 0.0:
                        Dk = -g
                self._cg_dir, self._g_prev = Dk, g
                d = self._taper(x, Dk)
                if d is None or np.dot(d, grad_j) >= 0.0:
                    d = p
                D = d[:, None]
                print(f"\nFWI iter {it} - mode subspace-cg - gamma {gamma} - Full cost function : {J}\n", flush=True)
                count = [0]

                def eval_f(al, D=D):
                    count[0] += 1
                    return self.func_full(self._point(x, D, [al]), *args)
                res = self.parabolic_line_search(x, d, grad_j, J, eval_f)
                if res is not None:
                    alpha_star, Jup, _ = res
                else:
                    alpha_star, Jup = self.classic_prod_fallback(J, eval_f)
                self.alpha = alpha_star
                a = np.array([alpha_star])
                n_full = count[0]
                mode = "subspace-cg"
            else:
                dirs = self._directions(x, p)
                D = np.column_stack(dirs)
                slopes = D.T @ grad_j
                if self.variant == "full":
                    print(f"\nFWI iter {it} - mode subspace-full{D.shape[1]} - gamma {gamma} - Full cost function : {J}\n", flush=True)
                    a, Jup, n_full = self._full_subspace(x, D, slopes, J, args)
                    if a[0] > 0:
                        self.alpha = float(a[0])
                    mode = f"subspace-full{D.shape[1]}"
                else:
                    self.build_basis(x, [D[:, i] for i in range(D.shape[1])], *args)
                    print(f"\nFWI iter {it} - mode subspace-rom{D.shape[1]} - gamma {gamma} - Full cost function : {J}\n", flush=True)
                    a, Jup, J0log, n_rom = self._rom_subspace(x, D, grad_j, args)
                    mode = f"subspace-rom{D.shape[1]}"

            x_new = self._point(x, D, a)
            step = x_new - x
            if np.max(np.abs(step)) > 0:
                self._last_tau = float(np.max(np.abs(step)))
                self._steps.insert(0, step)
                del self._steps[self.n_directions:]
            x = x_new
            if self.callback is not None:
                self.callback(x)
            self._log_line_search(iter=it, freq=band, mode=mode, gamma_dir=gamma, alpha=float(a[0]),
                                a=",".join(f"{v:.6e}" for v in a), slopes=",".join(f"{v:.6e}" for v in (D.T @ grad_j)),
                                J0=J0log, Jup=Jup, Jtrue_commit=None, n_full=n_full, n_rom=n_rom)
        return x
