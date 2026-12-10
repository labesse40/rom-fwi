"""Full-waveform inversion problem: objective, gradient and reduced-order
(MOR-TL) evaluations over all the shots of an acquisition.

:class:`FWIProblem` owns the solver, the shots and the inversion settings
(model parametrization, bounds, frequency bands, observed data) and exposes
the callables used by the optimizers in :mod:`utilities2D.optim`:

=======================  ====================================================
``cost(x)``              full-order misfit at ``x`` (classic FWI)
``gradient(x)``          gradient and descent direction at ``x``
``cost_rom(x, alpha)``   reduced-order misfit at ``x + alpha d`` (MOR-TL)
``cost_full(x)``         full-order misfit, ROM solver in full-order mode
``gradient_rom(x)``      gradient at ``x`` and reduced basis construction
``build_subspace_basis`` reduced basis along several directions
``callback(x)``          writes the committed model of each iteration
``last_true_cost()``     full-order misfit at the last gradient point
=======================  ====================================================

Shots are processed one after the other by all the ranks of the
communicator (domain decomposition); the per-shot misfits and gradients are
summed in memory on rank 0 and broadcast.
"""
import os

import h5py
import numpy as np
from mpi4py import MPI

from ..io.segy import SEGYTraceOutput
from ..processing.filter import frequency_filter
from ..processing.interpolate import linear_interpolation
from .misfit import ObservedData, shot_misfit
from .propagation import adjoint_pass, forward_pass


def write_model(filename, x, comm=None):
    """Write a global model array to ``filename`` (dataset "velocity")."""
    if comm is None or comm.Get_rank() == 0:
        with h5py.File(filename, "w") as h:
            h.create_dataset("velocity", data=np.asarray(x, dtype=np.float64), chunks=True, maxshape=(x.shape[0],))
    if comm is not None:
        comm.Barrier()


class FWIProblem:
    """FWI objective and gradient over the shots of an acquisition.

    Parameters
    ----------
    solver : AcousticSolver2D or AcousticSolver2DRom
        Initialized solver (``initialize`` and ``init_fields`` called), in
        ``solver_type="FWI"`` mode. The reduced-order methods need an
        :class:`~utilities2D.solvers.AcousticSolver2DRom`.
    shots : sequence of Shot2D
        Shots of the acquisition.
    model : numpy.ndarray
        Starting model (global, one value per cell, in ``parametrization``).
    data_directory : str
        Directory of the observed SEG-Y traces.
    data_pattern : str
        ``"<rootname>;<digits>;<extension>"`` of the observed trace files,
        e.g. ``"seismoTrace_shot;5;.sgy"`` -> ``seismoTrace_shot00001.sgy``.
    parametrization : {"c", "1/c", "1/c2"}
        Model parametrization.
    bounds : (float, float)
        Bounds of the model, in its parametrization.
    bands : sequence
        Frequency bands (upper frequency of the source/data filter, or
        "all"); the current band is :attr:`band`.
    min_depth : float
        The descent direction is zeroed above this depth.
    direction_mask : numpy.ndarray, optional
        Weight applied to the descent direction, one value per cell (e.g. 0
        near sources and receivers that are not at the surface, tapering to
        1 away from them); complements ``min_depth``.
    export_traces, export_residuals : bool
        Export the simulated traces / residuals as SEG-Y.
    trace_directory : str
        Output directory of the exported traces.
    snapshot_samples_per_period : float
        If > 0, wavefield snapshots for the gradient are stored with this
        many samples per period of the band's highest frequency (never more
        often than ``solver.dt_wavefield``).
    debug : bool
        Save every gradient and descent direction (``fullGradient<n>.hdf5``,
        ``directionFullGradient<n>.hdf5``) and the misfit history of each
        band (``fullCostFunction<band>.txt``).
    comm : MPI.Comm
        Communicator of the solver.
    """

    def __init__(self, solver, shots, model, data_directory, data_pattern="seismoTrace_shot;5;.sgy",
                 parametrization="c", bounds=(None, None), bands=("all",), min_depth=0.0, direction_mask=None,
                 export_traces=False, export_residuals=False, trace_directory="seismicTraces",
                 snapshot_samples_per_period=0.0, debug=False, comm=None):
        self.solver = solver
        self.shots = list(shots)
        self.model = np.array(model, dtype=np.float64)
        self.data_directory = data_directory
        self.data_pattern = data_pattern
        self.parametrization = parametrization
        self.low, self.high = bounds
        self.bands = list(bands)
        self.band = 0
        self.min_depth = min_depth
        self.direction_mask = None if direction_mask is None else np.asarray(direction_mask, dtype=np.float64)
        if self.direction_mask is not None and self.direction_mask.shape != self.model.shape:
            raise ValueError(f"direction_mask has {self.direction_mask.size} values, the model has {self.model.size}")
        self.export_traces = export_traces
        self.export_residuals = export_residuals
        self.trace_directory = trace_directory
        self.snapshot_samples_per_period = snapshot_samples_per_period
        self.debug = debug
        self.comm = MPI.COMM_WORLD if comm is None else comm
        self.rank = self.comm.Get_rank()

        self.iteration = 1        # index of the next committed model
        self.gradient_count = 1   # index of the next gradient evaluation
        self._last_true_cost = None
        self._direction = None    # last descent direction (-dir_j), basis direction of the ROM

        self.solver.set_model_parametrization(parametrization)

    # ------------------------------------------------------------------
    # helpers
    @property
    def frequency(self):
        """Upper frequency of the current band."""
        return self.bands[self.band]

    def set_band(self, band):
        self.band = band

    def last_true_cost(self):
        """Full-order misfit at the point of the last gradient evaluation."""
        return self._last_true_cost

    def _say(self, *args, **kwargs):
        if self.rank == 0:
            print(*args, flush=True, **kwargs)

    def _set_model(self, x):
        self.solver.update_model(x, self.low, self.high, self.comm)
        self.solver.reinit_solver(self.comm)

    def _observed(self, shot):
        rootname, digits, extension = self.data_pattern.split(";")
        filename = os.path.join(self.data_directory, rootname) + f"{int(shot.id):0{digits}d}{extension}"
        solver = self.solver
        return ObservedData(filename,
                            filtering=[frequency_filter, self.frequency, solver.dt_seismo],
                            interpolate=[linear_interpolation, solver.max_time, solver.dt, solver.dt_seismo],
                            cache=True)

    def _set_shot(self, shot, comm=None):
        self.solver.reset_pressure_at_receivers(len(shot.get_receiver_coords()))
        self.solver.compute_src_and_rcv_constants(sources_coords=shot.get_source_coords()[0],
                                              receivers_coords=shot.get_receiver_coords(), comm=comm)

    def _filtered_source(self):
        self.solver.getsrcvalues()
        self.solver.filter_source(self.frequency)

    def _export(self, data, shot, directory, suffix=""):
        rootname = f"seismoTrace_shot{shot.id}_{int(self.solver.source_freq)}{suffix}"
        SEGYTraceOutput(data, rootname=rootname, directory=directory).export(
            receiver_coords=shot.get_receiver_coords(), source_coords=shot.get_source_coords()[0],
            dt=self.solver.dt_seismo, comm=self.comm)

    def _total(self, value):
        """Broadcast a sum held by rank 0."""
        return self.comm.bcast(value, root=0)

    def _log_cost(self, J):
        if self.debug and self.rank == 0:
            with open(f"fullCostFunction{int(self.frequency)}.txt", "a") as f:
                f.write(f"{J}\n")

    def _direction_from_gradient(self, grad_j):
        """Descent direction: the gradient zeroed above ``min_depth`` and
        weighted by ``direction_mask``."""
        sub = self.solver.subdomain
        L = self.solver.L
        ly = float(L[-1]) if isinstance(L, (list, tuple)) else float(L)
        # The gradient is global (one value per cell of the whole mesh, row by
        # row from the surface): use the global mesh, not the rank's subdomain.
        # Cells lying entirely above min_depth are zeroed.
        n_rows = min(int(np.floor(self.min_depth / (ly / sub.Iyg) + 1e-9)), sub.Iyg)
        dir_j = np.copy(grad_j)
        dir_j[:n_rows * sub.Ixg] = 0.0
        if self.direction_mask is not None:
            dir_j *= self.direction_mask
        return dir_j

    # ------------------------------------------------------------------
    # forward evaluations
    def _forward_shot(self, shot, observed=None):
        """Forward of one shot (solver already set); returns its misfit on
        rank 0 when ``observed`` is given, else None."""
        solver, comm = self.solver, self.comm
        forward_pass(solver, shot, comm)

        if getattr(solver, "solver_rom", False) and not self.export_traces and not self.export_residuals:
            # Reduced forward: the traces were summed on rank 0, the only
            # rank that computes the misfit.
            simulated_data = solver.PAtRecvs if self.rank == 0 else None
        else:
            simulated_data = solver.get_pressure_at_receivers(comm)

        if self.export_traces:
            self._export(simulated_data, shot, self.trace_directory)

        if observed is None:
            return None

        cost = None
        if self.rank == 0 or self.export_residuals:
            residual = observed.residual(simulated_data)
        if self.rank == 0:
            cost = shot_misfit(residual, solver.dt_seismo)
        if self.export_residuals:
            self._export(residual, shot, "residual")
        return cost

    def _rom_setup(self, shot, mode, alpha=0.0, order=0, capture_order=-1, epsilon=1e-2, directions=None):
        """Solver state of one shot for a ROM-capable forward:
        ``"rom"`` reduced evaluation at ``alpha``, ``"frechet"`` full-order
        forward with Taylor recurrence / basis capture, ``"full"`` plain
        full-order forward."""
        solver = self.solver
        if mode == "rom":
            solver.shot_id = shot.id
            solver.solver_rom = True
            solver.alpha = alpha
            solver.set_reduced_model(self.comm)
        elif mode == "full":
            solver.solver_rom = False
            solver.order_frechet = 0
            solver.order_gs = -1
        elif mode == "frechet":
            solver.shot_id = shot.id
            solver.solver_rom = False
            solver.order_frechet = order
            solver.order_gs = capture_order
            solver.epsilon_gs = epsilon
            solver.set_direction_frechet(directions, self.comm)
        else:
            raise ValueError(f"Unknown ROM mode {mode!r}")

    def _rom_forward_all(self, mode, misfit=True, **setup):
        """Forward of every shot with the ROM solver in ``mode``; returns the
        total misfit (or None)."""
        self._filtered_source()
        total = 0.0
        for shot in self.shots:
            self._rom_setup(shot, mode, **setup)
            self._set_shot(shot, comm=self.comm)
            cost = self._forward_shot(shot, self._observed(shot) if misfit else None)
            if cost is not None:
                total += cost
            self._say("Shot", shot.id, "done\n")
            self.comm.Barrier()
        return self._total(total) if misfit else None

    def cost(self, x):
        """Full-order misfit at ``x`` (classic FWI evaluator)."""
        self._set_model(x)
        total = 0.0
        for shot in self.shots:
            self._filtered_source()
            self._set_shot(shot)
            cost = self._forward_shot(shot, self._observed(shot))
            if cost is not None:
                total += cost
            self._say("Shot", shot.id, "done\n")
            self.comm.Barrier()
        J = self._total(total)
        self._log_cost(J)
        self._say(f"\nFrequency {self.frequency} - F = {J}\n")
        return J

    def cost_rom(self, x, alpha=None):
        """Reduced-order misfit along the current basis direction.

        With ``alpha`` the reduced model ``x + alpha d`` is evaluated on the
        basis of the last :meth:`gradient_rom` / :meth:`build_subspace_basis`
        call (``x`` is not used: it is the point of that basis). Without
        ``alpha`` a full-order forward is run on the current solver model.
        """
        if alpha is not None:
            J = self._rom_forward_all("rom", alpha=alpha)
        else:
            J = self._rom_forward_all("frechet", order=0, capture_order=-1, epsilon=1e-2, directions=None)
        self._log_cost(J)
        self._say(f"\nFrequency {self.frequency} - F = {J}\n")
        return J

    def cost_full(self, x):
        """Full-order misfit at ``x`` with the ROM solver (full-order mode)."""
        self._set_model(x)
        J = self._rom_forward_all("full")
        self._log_cost(J)
        self._say(f"\nFrequency {self.frequency} - F(full order) = {J}\n")
        return J

    # ------------------------------------------------------------------
    # gradient
    def _gradient_shot(self, shot, observed, with_cost):
        """Forward, residual and adjoint of one shot (solver already set).
        Returns (misfit or None, gradient) on rank 0, (None, None) elsewhere."""
        solver, comm = self.solver, self.comm
        interval = int(round(solver.dt_wavefield/solver.dt))
        # Band-adapted snapshot interval: the gradient integrates the product
        # of two wavefields band-limited to fmax+1 Hz (filter_source), so
        # snapshot_samples_per_period (> 2) samples per period of fmax+1 are
        # enough; dt_wavefield is a lower bound. solver.dt_wavefield is set to
        # the interval used, which weights the sum of the snapshots.
        dt_wavefield_param = solver.dt_wavefield
        spp = self.snapshot_samples_per_period
        fmax = getattr(solver, "maxfreq", None)
        if spp > 0 and fmax:
            interval = max(interval, int(1.0 / (spp * (fmax + 1.0) * solver.dt)))
            solver.dt_wavefield = interval * solver.dt

        forward_pass(solver, shot, comm, interval, "ForwardWavefields")

        simulated_data = solver.get_pressure_at_receivers(comm)
        suffix = f"_{self.gradient_count}"
        if self.export_traces:
            self._export(simulated_data, shot, self.trace_directory, suffix)

        residual = observed.residual(simulated_data)

        # Misfit of the residual sampled at dt_seismo, as in the forward
        # evaluations: computed BEFORE the interpolation to dt below.
        cost = shot_misfit(residual, solver.dt_seismo) if (with_cost and self.rank == 0) else None

        if self.export_residuals:
            self._export(residual, shot, "residual", suffix)

        if solver.dt != solver.dt_seismo:
            residual = linear_interpolation(residual, solver.max_time, solver.dt_seismo, solver.dt)

        # Adjoint: the receivers become the sources and vice versa.
        solver.reset_pressure_at_receivers(len(shot.get_source_coords()[0]))
        solver.update_source_value(residual)

        gradient = adjoint_pass(solver, shot, comm, interval)
        solver.dt_wavefield = dt_wavefield_param
        return cost, gradient

    def _gradient_all(self, with_cost, before_shot=None):
        """Sum over the shots of the misfits and gradients (rank 0)."""
        total, full = 0.0, None
        print(f"iterfwi = {self.gradient_count}", flush=True)
        for shot in self.shots:
            if before_shot is not None:
                before_shot(shot)
            self._set_shot(shot)
            self._filtered_source()
            cost, grad = self._gradient_shot(shot, self._observed(shot), with_cost)
            if self.rank == 0:
                full = grad.copy() if full is None else full + grad
                if cost is not None:
                    total += cost
            self._say("Shot", shot.id, "done\n")
            self.comm.Barrier()

        if self.rank != 0:
            full = np.empty(self.model.shape[0], dtype=np.float64)
        self.comm.Bcast(full, root=0)
        return (self._total(total) if with_cost else None), full

    def _save_debug(self, grad_j, dir_j):
        if self.debug and self.rank == 0:
            n = self.gradient_count
            with h5py.File(f"fullGradient{n}.hdf5", "w") as h:
                h.create_dataset("fullGradient", data=grad_j)
            with h5py.File(f"directionFullGradient{n}.hdf5", "w") as h:
                h.create_dataset("direction", data=dir_j)

    def gradient(self, x, compute_full_cf=False):
        """Gradient at ``x`` (classic FWI).

        Returns ``(grad_j, dir_j)``, or ``(grad_j, dir_j, J)`` with the misfit at
        ``x`` when ``compute_full_cf`` is set; ``dir_j`` is the descent direction
        (gradient muted above ``min_depth`` and weighted by ``direction_mask``).
        """
        self.model[:] = x[:]
        self._set_model(x)
        J, grad_j = self._gradient_all(with_cost=compute_full_cf)
        dir_j = self._direction_from_gradient(grad_j)
        self._save_debug(grad_j, dir_j)
        self.gradient_count += 1

        if compute_full_cf:
            self._log_cost(J)
            return grad_j, dir_j, J
        return grad_j, dir_j

    def gradient_rom(self, x, compute_full_cf=False, basis_mode="current", frechet_order=1):
        """Gradient at ``x`` and reduced basis for the MOR-TL line search.

        basis_mode
            ``"current"``: after the gradient, a Frechet pass along the new
            direction d_k builds the basis (L = 1).
            ``"fused"``: the basis is captured during the gradient's own
            forward, along the previous direction d_{k-1} (no extra pass).
            ``"none"``: plain gradient, no basis.

        The full-order misfit at ``x`` (free with the gradient) is available
        through :meth:`last_true_cost`. With ``compute_full_cf`` the returned
        misfit is the ROM misfit at alpha = 0 in ``"current"`` mode (the
        reference of the ROM line search), the full-order one otherwise.
        """
        solver, comm = self.solver, self.comm
        self.model[:] = x[:]

        previous = None
        if basis_mode == "fused" and frechet_order > 0:
            if self._direction is None:
                # No previous direction yet (first call of the run): use the
                # exact "current" scheme.
                basis_mode = "current"
            else:
                previous = self._direction.copy()

        self._set_model(x)
        solver.solver_rom = False
        if basis_mode != "fused":
            solver.order_frechet = 0
            solver.order_gs = -1

        def capture_basis(shot):
            # Fused basis construction: the Taylor recurrence along d_{k-1}
            # is co-propagated with this shot's gradient forward, which
            # captures the reduced basis (orders 0..L); the last forward step
            # writes the reduced operators of the shot.
            solver.shot_id = shot.id
            solver.order_frechet = frechet_order
            solver.order_gs = frechet_order
            solver.set_direction_frechet(previous if frechet_order > 0 else None, comm)

        J, grad_j = self._gradient_all(with_cost=True,
                                      before_shot=capture_basis if basis_mode == "fused" else None)
        dir_j = self._direction_from_gradient(grad_j)
        self._direction = -dir_j
        self._save_debug(grad_j, dir_j)

        if basis_mode == "current":
            self._set_model(x)
            self._rom_forward_all("frechet", misfit=False, order=1, capture_order=1, epsilon=0.01,
                                  directions=self._direction)

        self.gradient_count += 1
        self._last_true_cost = J
        self._log_cost(J)

        if not compute_full_cf:
            return grad_j, dir_j
        if basis_mode == "current":
            J = self._rom_forward_all("rom", alpha=0.0)
            self._log_cost(J)
        return grad_j, dir_j, J

    def build_subspace_basis(self, x, directions):
        """Reduced basis at ``x`` for a search in span(directions).

        One Frechet pass per shot propagates the state and one first-order
        tangent per direction (L = 1), captured in a single basis; the
        reduced model of ``x + sum_i a_i directions[i]`` is then evaluated
        with ``cost_rom(x, alpha=a)``. Each direction is normalized by its
        max-abs by the solver.
        """
        self._set_model(x)
        directions = [np.asarray(d, dtype=np.float64) for d in directions]
        self._rom_forward_all("frechet", misfit=False, order=1, capture_order=1, epsilon=0.01,
                              directions=directions if len(directions) > 1 else directions[0])

    # ------------------------------------------------------------------
    def callback(self, x):
        """Write the committed model of the iteration (velocityModel<n>.hdf5)."""
        model_file = f"velocityModel{self.iteration}.hdf5"
        write_model(model_file, x, self.comm)
        self._say(f"callback: Maximum value: {max(x)}")
        self._say(f"callback: Minimum value: {min(x)}")
        self._say("*"*80, f"Model {self.iteration} saved as `{model_file}`", "*"*80, sep="\n"*2)
        self.iteration += 1
