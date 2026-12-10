"""Builders shared by the command-line applications: acquisition, models and
solvers from a configuration (see :mod:`utilities2D.io.config`)."""
import h5py
import numpy as np

from ..acquisition import Acquisition2D


def _points(spec, name):
    """Explicit [[x, z], ...] list, or {start, end, count} equispaced line."""
    if isinstance(spec, dict):
        try:
            start, end, count = spec["start"], spec["end"], int(spec["count"])
        except KeyError as err:
            raise ValueError(f"[acquisition] {name}: a line needs 'start', 'end' and 'count'") from err
        if list(start) == list(end):
            count = 1
        xs = np.linspace(start[0], end[0], count).tolist()
        zs = np.linspace(start[1], end[1], count).tolist()
        return [[x, z] for x, z in zip(xs, zs)]
    points = [list(map(float, p)) for p in spec]
    if not points or any(len(p) != 2 for p in points):
        raise ValueError(f"[acquisition] {name} must be a line or a list of [x, z] points")
    return points


def build_acquisition(cfg):
    """One shot per source, all shots sharing the same receivers."""
    acq = cfg["acquisition"]
    return Acquisition2D(dt=cfg["time"]["dt"], sources=_points(acq["sources"], "sources"),
                         receivers=_points(acq["receivers"], "receivers"))


def read_model(filename, dataset, n_cells, comm):
    """Global model (one value per cell, row-major (nz, nx)) read by rank 0
    and broadcast."""
    if comm.Get_rank() == 0:
        with h5py.File(filename, "r") as f:
            model = np.asarray(f[dataset][:], dtype=np.float64).flatten()
        if model.size != n_cells:
            raise ValueError(f"{filename}:{dataset} holds {model.size} values, the mesh has {n_cells} cells")
    else:
        model = np.empty(n_cells, dtype=np.float64)
    comm.Bcast(model, root=0)
    return model


def to_parametrization(velocity, parametrization):
    """Velocity (m/s) -> model parameter ('c', '1/c' or '1/c2')."""
    if parametrization == "1/c2":
        return 1.0 / velocity**2
    if parametrization == "1/c":
        return 1.0 / velocity
    return np.array(velocity, dtype=np.float64)


def to_velocity(model, parametrization):
    """Model parameter -> velocity (m/s)."""
    if parametrization == "1/c2":
        return 1.0 / np.sqrt(model)
    if parametrization == "1/c":
        return 1.0 / model
    return np.array(model, dtype=np.float64)


def parameter_bounds(vmin, vmax, parametrization):
    """Velocity bounds -> (low, high) bounds of the model parameter."""
    if parametrization == "1/c2":
        return 1.0 / vmax**2, 1.0 / vmin**2
    if parametrization == "1/c":
        return 1.0 / vmax, 1.0 / vmin
    return vmin, vmax


def solver_arguments(cfg, solver_type):
    """Keyword arguments of AcousticSolver2D / AcousticSolver2DRom."""
    mesh, time, source, taper = cfg["mesh"], cfg["time"], cfg["source"], cfg["taper"]
    kwargs = dict(dt=time["dt"], min_time=time["t_min"], max_time=time["t_max"],
                  dt_seismo=time["dt_seismo"], dt_wavefield=time["dt_wavefield"],
                  source_type=source["type"], source_freq=source["frequency"], solver_type=solver_type,
                  L=[mesh["lx"], mesh["ly"]], Nxy=[int(mesh["nx"]), int(mesh["ny"])], K=int(mesh["order"]),
                  bound=mesh["boundary"], freesurface=mesh["free_surface"])
    if taper["enabled"]:
        kwargs.update(use_taper=True, sponge_width=taper["width"], sponge_factor=taper["factor"],
                      in_upper=taper["in_upper"], export_taper=taper["export"])
    return kwargs


def rom_arguments(cfg):
    """Keyword arguments specific to AcousticSolver2DRom."""
    rom = cfg["rom"]
    return dict(epsilon_gs=rom["epsilon"], buffer_size_gs=int(rom["buffer_size"]),
                tangent_snapshots_per_period=rom["tangent_snapshots_per_period"],
                dyadic_cadence=rom["dyadic_cadence"], rom_ranks=int(rom["rom_ranks"]),
                rom_slice_kb=rom["rom_slice_kb"], basis_directory=rom["basis_directory"])
