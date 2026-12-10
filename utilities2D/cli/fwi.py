"""Full-waveform inversion, classic or with MOR-TL reduced-order line
searches, over successive frequency bands.

Usage::

    mpirun -n 4 utilities2D-fwi common.toml fwi.toml [--restart velocityModel12.hdf5]

Each committed model is written as ``velocityModel<n>.hdf5`` (dataset
"velocity", in the model parametrization). ``--restart`` starts from such a
file instead of ``[model] file``.
"""
import argparse

import numpy as np
from mpi4py import MPI

from ..fwi import FWIProblem
from ..io.config import load_config
from ..optim import Minimizer2D, SteepestDescentOptimizerROM
from ..solvers import AcousticSolver2D, AcousticSolver2DRom
from .common import (build_acquisition, parameter_bounds, read_model, rom_arguments, solver_arguments,
                     to_parametrization, to_velocity)


def build_problem(cfg, comm=MPI.COMM_WORLD, restart=None):
    """Solver, FWI problem and optimizer described by the configuration."""
    rank = comm.Get_rank()
    inv = cfg["inversion"]
    param = inv["parametrization"]
    n_cells = int(cfg["mesh"]["nx"]) * int(cfg["mesh"]["ny"])

    if restart is not None:
        x0 = read_model(restart, "velocity", n_cells, comm)
    else:
        x0 = to_parametrization(read_model(cfg["model"]["file"], cfg["model"]["dataset"], n_cells, comm), param)
    low, high = parameter_bounds(*inv["velocity_bounds"], param)

    rom = inv["method"] == "rom"
    if rom:
        solver = AcousticSolver2DRom(**solver_arguments(cfg, "FWI"), **rom_arguments(cfg))
    else:
        solver = AcousticSolver2D(**solver_arguments(cfg, "FWI"))
    solver.initialize(rank, comm, to_velocity(x0, param))
    solver.init_fields()

    mask = None
    if inv["direction_mask"] is not None:
        mask = read_model(inv["direction_mask"], "mask", n_cells, comm)

    problem = FWIProblem(solver, build_acquisition(cfg).shots, x0, cfg["data"]["directory"], cfg["data"]["pattern"],
                         parametrization=param, bounds=(low, high), bands=inv["bands"], min_depth=inv["min_depth"],
                         direction_mask=mask,
                         export_traces=cfg["output"]["traces"], export_residuals=cfg["output"]["residuals"],
                         trace_directory=cfg["output"]["trace_directory"],
                         snapshot_samples_per_period=inv["snapshot_samples_per_period"], debug=inv["debug"], comm=comm)

    bounds = [[low, high]] * len(x0)
    options = dict(cfg["optimizer"])
    if rom:
        optimizer = SteepestDescentOptimizerROM(problem.cost_rom, jac=problem.gradient_rom, bounds=bounds,
                                                callback=problem.callback, options=options,
                                                func_full=problem.cost_full, true_cost=problem.last_true_cost,
                                                parametrization=param)
    else:
        optimizer = Minimizer2D(problem.cost, method="steepest_descent", jac=problem.gradient, bounds=bounds,
                                callback=problem.callback, options=options, parametrization=param)
    return problem, optimizer


def run_fwi(cfg, comm=MPI.COMM_WORLD, restart=None):
    """Run the inversion band after band; returns the final model."""
    problem, optimizer = build_problem(cfg, comm, restart)
    for band, frequency in enumerate(problem.bands):
        problem.set_band(band)
        if comm.Get_rank() == 0:
            print("\n" + "*" * 80, f"Frequency band {frequency}  [ {band + 1} / {len(problem.bands)} ]", "*" * 80,
                  sep="\n", flush=True)
        x = optimizer.optimize(x=problem.model, band=band)
        # The next band starts from the last committed model.
        problem.model[:] = np.asarray(x)[:]
    return problem.model


def main(argv=None):
    parser = argparse.ArgumentParser(description="2D acoustic full-waveform inversion (classic or MOR-TL)")
    parser.add_argument("config", nargs="+", help="TOML configuration file(s), merged in order")
    parser.add_argument("--restart", default=None,
                        help="start from this model file (dataset 'velocity', in the model parametrization)")
    args = parser.parse_args(argv)
    run_fwi(load_config(*args.config), restart=args.restart)


if __name__ == "__main__":
    main()
