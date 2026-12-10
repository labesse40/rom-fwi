"""Forward modeling: synthetic seismograms of every shot of the acquisition.

Usage::

    mpirun -n 4 utilities2D-modeling common.toml modeling.toml

The velocity model is ``[model] file``; the traces are written as SEG-Y in
``[data] directory`` with the naming ``[data] pattern``, i.e. directly usable
as observed data by ``utilities2D-fwi``.
"""
import argparse
import os

from mpi4py import MPI

from ..fwi.propagation import forward_step
from ..io.config import load_config
from ..io.segy import SEGYTraceOutput
from ..solvers import AcousticSolver2D
from .common import build_acquisition, read_model, solver_arguments


def run_modeling(cfg, comm=MPI.COMM_WORLD):
    rank = comm.Get_rank()
    acquisition = build_acquisition(cfg)
    mesh = cfg["mesh"]
    velocity = read_model(cfg["model"]["file"], cfg["model"]["dataset"], int(mesh["nx"]) * int(mesh["ny"]), comm)

    solver = AcousticSolver2D(**solver_arguments(cfg, "modelling"))
    solver.initialize(rank, comm, velocity)
    solver.init_fields()

    directory = cfg["data"]["directory"]
    rootname, digits, extension = cfg["data"]["pattern"].split(";")
    if extension != ".sgy":
        raise ValueError("[data] pattern: only the '.sgy' extension is supported")
    if rank == 0:
        os.makedirs(directory, exist_ok=True)
        print(f"{len(acquisition.shots)} shots, {len(acquisition.shots[0].get_receiver_coords())} receivers", flush=True)

    for shot in acquisition.shots:
        solver.reset_pressure_at_receivers(len(shot.get_receiver_coords()))
        solver.compute_src_and_rcv_constants(sources_coords=shot.get_source_coords()[0],
                                             receivers_coords=shot.get_receiver_coords())
        t = 0
        while t < solver.max_time:
            forward_step(solver, t, comm)
            t += solver.dt

        data = solver.get_pressure_at_receivers(comm)
        SEGYTraceOutput(data, rootname=f"{rootname}{int(shot.id):0{digits}d}", directory=directory).export(
            receiver_coords=shot.get_receiver_coords(), source_coords=shot.get_source_coords()[0],
            dt=solver.dt_seismo, comm=comm)
        solver.reset_wavefields()
        if rank == 0:
            print(f"Shot {shot.id} done", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="2D acoustic SEM forward modeling")
    parser.add_argument("config", nargs="+", help="TOML configuration file(s), merged in order")
    args = parser.parse_args(argv)
    run_modeling(load_config(*args.config))


if __name__ == "__main__":
    main()
