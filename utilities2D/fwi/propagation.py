"""Time stepping of one shot: forward propagation and adjoint (backward)
propagation with gradient accumulation."""
import time as wallclock

from mpi4py import MPI


def forward_step(solver, time, comm=None):
    """Advance the solver by one time step and record the receivers.

    Parameters
    ----------
    solver : AcousticSolver2D
        Initialized solver, sources/receivers already set for the shot.
    time : float
        Simulation time of the step.
    comm : MPI.Comm, optional
        Communicator of the solver (default: COMM_WORLD).
    """
    comm = MPI.COMM_WORLD if comm is None else comm
    solver.execute(timesample=int(round(time/solver.dt)), comm=comm)

    if (not (int(round(time / solver.dt)) % int(round(solver.dt_seismo / solver.dt)))) and (time >= 0.0):
        solver.update_pressure_at_receivers(timesample=int(round(time / solver.dt_seismo)))


def forward_pass(solver, shot, comm, snapshot_interval=-1, snapshot_directory="ForwardWavefields"):
    """Forward propagation of one shot over the whole time window.

    The solver must be initialized, its seismogram sized for the shot
    (``reset_pressure_at_receivers``) and its source/receiver constants computed.

    Parameters
    ----------
    snapshot_interval : int
        Store the wavefield every ``snapshot_interval`` time steps for the
        gradient (-1: no storage).
    """
    rank = comm.Get_rank()

    if rank == 0:
        print("\nForward ", shot.id)

    if getattr(solver, "solver_rom", False):
        # Reduced forward: whole time loop distributed over the ranks.
        start = wallclock.time()
        solver.run_reduced_forward(comm)
        solver.reset_wavefields()
        print("Solver Time:", wallclock.time()-start)
        return

    time = solver.min_time_sim
    dt = solver.dt
    cycle = int(round(solver.min_time_sim/dt))
    max_cycle = int(round(solver.max_time/dt))

    start = wallclock.time()
    while cycle < max_cycle:
        if rank == 0 and cycle % 100 == 0:
            print(f"Forward, time = {time:.3f}s, cycle = {int(cycle):d}\n", flush=True)

        if snapshot_interval != -1 and cycle > 0 and not cycle % snapshot_interval:
            solver.save_snapshot(shot.id, cycle, comm, snapshot_directory)

        forward_step(solver, time, comm)

        time += dt
        cycle += 1

    solver.reset_wavefields()
    print("Solver Time:", wallclock.time()-start)


def adjoint_step(solver, time, record=False):
    """Advance the adjoint (backward) problem by one time step.

    Sources and receivers are swapped with respect to the forward step; the
    adjoint field at the sources is recorded only when ``record`` is set.
    """
    solver.execute(timesample=int(round(time/solver.dt)), dirflag="backward")
    if record:
        solver.update_pressure_at_receivers(timesample=int(round(time / solver.dt_seismo)), flag="backward")


def adjoint_pass(solver, shot, comm, gradient_interval=-1, record=False):
    """Backward propagation of the adjoint source of one shot.

    The gradient is accumulated every ``gradient_interval`` steps from the
    snapshots stored by :func:`forward_pass`.

    Returns
    -------
    numpy.ndarray or None
        Gradient of the shot (global, one value per cell) on rank 0, None on
        the other ranks.
    """
    rank = comm.Get_rank()

    if rank == 0:
        print("\nBackward ", shot.id, flush=True)

    time = solver.max_time_sim
    dt = solver.dt
    max_cycle = int(round(solver.max_time_sim / solver.dt))
    cycle = max_cycle
    while cycle > 0:
        if rank == 0 and cycle % 100 == 0:
            print(f"Backward, time = {time:.3f}s, cycle = {int(cycle):d}\n", flush=True)

        adjoint_step(solver, time, record=record)

        if gradient_interval != -1 and cycle < max_cycle and not cycle % gradient_interval:
            solver.update_gradient(cycle, shot.id)

        time -= dt
        cycle -= 1

    gradient = solver.gather_gradient(comm)
    solver.reset_wavefields(resetall=True)
    return gradient
