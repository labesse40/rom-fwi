"""Steepest-descent FWI optimizer on full-order cost evaluations."""
from mpi4py import MPI

import numpy as np

from .base import Minimizer2D, check_options


class SteepestDescentOptimizer(Minimizer2D):
    OPTIONS = frozenset({"alpha", "brent_tol", "escalate_factor", "k1", "k2", "line_search", "max_escalate", "maxiter", "maxls", "miniter", "minls", "nb_cf_check", "p1", "p2", "wolfe_conditions"})

    def __init__(self, func, jac=False, hess=None, hessp=None, bounds=None, constraints=(), tol=None, callback=None, options=None, parametrization="c"):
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
        self.wolfe_conditions = options.get("wolfe_conditions", False)
        self.k1 = options.get("k1", 0.2)
        self.k2 = options.get("k2", 0.8)
        # Line-search strategy: "geometric" (p1/p2 geometric search,
        # default), "parabolic_slope" (one forward + the free
        # directional slope), "parabolic3" (two forwards, parabola
        # through 3 points),
        # "parabolic_escalate" (bracket by geometric escalation of the
        # probe, then one inverse-parabola jump) or "parabolic_brent"
        # (same bracket, then Brent refinement: inverse parabolas
        # guarded by golden-section halves).
        self.line_search = options.get("line_search", "geometric")
        # Parameters of the escalation/Brent strategies. On the
        # classic-prod iterations every probe is a full-order batch
        # (~20 s wall at 3 Hz): cap max_escalate there accordingly.
        self.escalate_factor = options.get("escalate_factor", 2.0)
        self.max_escalate = options.get("max_escalate", 12)
        self.brent_tol = options.get("brent_tol", 1e-2)
        self.mpi_rank = MPI.COMM_WORLD.Get_rank()

        if self.maxls < self.minls:
            self.maxls = self.minls

        if self.maxiter < self.miniter:
            self.maxiter = self.miniter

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
        iter = 0
        Jup = 0
        success = 0
        check_j = np.zeros(self.nb_cf_check)
        model = self.parametrization

        print("\n\nStarting steepest descent optimization\n", flush=True)
        while iter < self.maxiter and not success:

            line_search_iteration = 0
            alpha = self.alpha

            if iter == 0:
                grad_j, d, J = self.jac( x, *args, compute_full_cf=True )
                check_j[0] = J

            else:
                grad_j, d = self.jac( x, *args )
                J = Jup

            if max(abs(d)) > 0:
                d = - d / max(abs(d))
            else:
                d = np.zeros_like(d)  # Set d to zero if all elements are zero

            if self.mpi_rank == 0:
                with open("fullCostFunction.txt", "a") as f:
                    f.write(f"{iter} \t {str(J)}\n")

            print(f"\nFWI iter {iter} - Full cost function : {J}\n", flush=True)

            if self.line_search in ("parabolic_slope", "parabolic3", "parabolic_escalate", "parabolic_brent"):
                # Production parabolic strategies: probe along d, fit the
                # parabola, take its vertex (confirmed by evaluation).
                # Falls back to the geometric search below when the fit
                # is unusable (non-convex, vertex outside the safeguard
                # window, or no true decrease).
                def _evaluate_full_order(alpha, x=x, d=d):
                    xup = np.clip(x + alpha * d, self.bounds[0][0], self.bounds[0][1])
                    return self.func(xup, *args)

                result = self.parabolic_line_search(x, d, grad_j, J, _evaluate_full_order)
                if result is not None:
                    alpha_star, Jup, xup = result
                    self.alpha = alpha_star
                    x = xup

                    if self.callback is not None:
                        self.callback( x )

                    self._log_line_search(iter=iter, freq=band,
                                        mode="classic-" + self.line_search,
                                        alpha=alpha_star, J0=J, Jup=Jup)

                    iter += 1
                    check_j[iter % self.nb_cf_check] = Jup

                    continue

                self._log_line_search(iter=iter, freq=band,
                                    mode="classic-" + self.line_search + "-fallback",
                                    alpha=self.alpha, J0=J, Jup="NA")
                print("Parabolic fit unusable; falling back to the geometric line search.", flush=True)

            while True:
                print(f"Line search iteration {line_search_iteration} - alpha = {alpha}", flush=True)
                xup = x + alpha * d[:]
                # Constraining model to bounds
                xup = np.clip(xup, self.bounds[0][0], self.bounds[0][1])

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

                Jup = self.func( xup, *args )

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

                    if not all( check_j ):
                        if Jup >= J:
                            alpha *= 0.1 * self.p2**self.maxls
                            xup = x + alpha * d

                            # Constraining model to bounds
                            xup = np.clip(xup, self.bounds[0][0], self.bounds[0][1])

                        x = xup

                        if self.callback is not None:
                            self.callback( x )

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

                            iter += 1
                            check_j[iter % self.nb_cf_check] = Jup

                            break

                # Minimum number of linesearch iterations reached
                elif line_search_iteration >= self.minls and line_search_iteration < self.maxls:
                    line_search_iteration += 1

                    if not all( check_j ):
                        if Jup < J:
                            x = xup

                            if self.callback is not None:
                                self.callback(x)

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
