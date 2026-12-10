"""TOML configuration of the modeling and FWI applications.

A configuration file is organized in sections; the defaults below apply to
every key that is omitted. See ``examples/`` for complete files.

.. code-block:: toml

    [mesh]                 # rectangular domain of nx * ny spectral elements
    lx = 1000.0            # size along x (m)
    ly = 500.0             # size along z (m), z pointing downwards
    nx = 100
    ny = 50
    order = 2              # polynomial order of the elements
    boundary = "abc"       # "abc" (absorbing), "neumann" or "dirichlet"
    free_surface = false

    [time]
    t_max = 0.6            # s
    dt = 2.0e-4            # time step of the solver
    dt_seismo = 4.0e-4     # sampling of the traces
    dt_wavefield = 8.0e-4  # sampling of the snapshots used by the gradient

    [source]
    type = "ricker2"
    frequency = 10.0

    [acquisition]          # lines {start, end, count} or explicit [[x, z], ...]
    sources = { start = [200.0, 5.0], end = [800.0, 5.0], count = 3 }
    receivers = { start = [50.0, 20.0], end = [950.0, 20.0], count = 20 }

    [model]                # HDF5 velocity model (ny * nx values, m/s)
    file = "vp.hdf5"
    dataset = "velocity"

    [data]                 # observed traces (written by the modeling app)
    directory = "observed"
    pattern = "seismoTrace_shot;5;.sgy"

    [inversion]
    method = "rom"         # "classic" or "rom" (MOR-TL line searches)
    parametrization = "1/c2"
    velocity_bounds = [1500.0, 3000.0]
    bands = [5.0, 8.0]     # upper frequency of each band, or ["all"]
    min_depth = 30.0       # the update is zeroed above this depth (m)
    # direction_mask = "mask.hdf5"  # optional weight of the update (dataset "mask")

    [optimizer]            # options of the optimizer (see utilities2D.optim)
    maxiter = 10

    [rom]                  # reduced-order solver (method = "rom")
    epsilon = 0.01
"""
import copy
import os

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

DEFAULTS = {
    "mesh": {"lx": None, "ly": None, "nx": None, "ny": None, "order": 2, "boundary": "abc", "free_surface": False},
    "time": {"t_min": 0.0, "t_max": None, "dt": None, "dt_seismo": None, "dt_wavefield": None},
    "source": {"type": "ricker2", "frequency": None},
    "acquisition": {"sources": None, "receivers": None},
    "model": {"file": None, "dataset": "velocity"},
    "data": {"directory": "observed", "pattern": "seismoTrace_shot;5;.sgy"},
    "output": {"traces": False, "residuals": False, "trace_directory": "seismicTraces"},
    "taper": {"enabled": False, "width": 0.1, "factor": 1.0, "in_upper": False, "export": False},
    "inversion": {"method": "rom", "parametrization": "1/c2", "velocity_bounds": [500.0, 8500.0],
                  "bands": ["all"], "min_depth": 0.0, "direction_mask": None, "snapshot_samples_per_period": 0.0, "debug": False},
    "optimizer": {},
    "rom": {"epsilon": 0.01, "buffer_size": 100, "tangent_snapshots_per_period": 10.0, "dyadic_cadence": False,
            "rom_ranks": 0, "rom_slice_kb": 256.0, "basis_directory": "phi"},
}
REQUIRED = {"mesh": ("lx", "ly", "nx", "ny"), "time": ("t_max", "dt"), "source": ("frequency",),
            "acquisition": ("sources", "receivers"), "model": ("file",)}
OPEN_SECTIONS = ("optimizer",)
# Input paths, resolved relative to the configuration file that sets them
# (outputs are written relative to the working directory).
INPUT_PATHS = (("model", "file"), ("data", "directory"), ("inversion", "direction_mask"))


def load_config(*paths):
    """Read TOML configuration file(s) and complete them with the defaults.

    Several files are merged in order, section by section (a later file
    overrides the keys of an earlier one), so that a case can be described
    as a shared file plus a few specific keys. Unknown sections or keys
    raise a ValueError (a misspelled key would otherwise silently fall back
    to its default). The input paths ([model] file, [data] directory,
    [inversion] direction_mask) are relative to the file that sets them."""
    user = {}
    for path in paths:
        with open(path, "rb") as f:
            content = tomllib.load(f)
        base = os.path.dirname(os.path.abspath(path))
        for section, key in INPUT_PATHS:
            value = content.get(section, {}).get(key) if isinstance(content.get(section), dict) else None
            if isinstance(value, str) and not os.path.isabs(value):
                content[section][key] = os.path.normpath(os.path.join(base, value))
        for section, values in content.items():
            if isinstance(values, dict) and isinstance(user.get(section), dict):
                user[section].update(values)
            else:
                user[section] = values
    return complete_config(user)


def complete_config(user):
    cfg = copy.deepcopy(DEFAULTS)
    for section, values in user.items():
        if section not in cfg:
            raise ValueError(f"Unknown configuration section [{section}]; valid sections are {sorted(cfg)}")
        if not isinstance(values, dict):
            raise ValueError(f"[{section}] must be a table")
        if section not in OPEN_SECTIONS:
            unknown = sorted(set(values) - set(cfg[section]))
            if unknown:
                raise ValueError(f"Unknown key(s) {unknown} in [{section}]; valid keys are {sorted(cfg[section])}")
        cfg[section].update(values)
    for section, keys in REQUIRED.items():
        missing = [k for k in keys if cfg[section][k] is None]
        if missing:
            raise ValueError(f"Missing required key(s) {missing} in [{section}]")
    if cfg["inversion"]["parametrization"] not in ("c", "1/c", "1/c2"):
        raise ValueError("[inversion] parametrization must be 'c', '1/c' or '1/c2'")
    if cfg["inversion"]["method"] not in ("classic", "rom"):
        raise ValueError("[inversion] method must be 'classic' or 'rom'")
    return cfg
