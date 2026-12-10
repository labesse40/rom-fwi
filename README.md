# utilities2D — 2D acoustic FWI with MOR-TL reduced-order line searches

`utilities2D` solves the 2D acoustic wave equation with a spectral-element
method (SEM) and runs full-waveform inversion (FWI) on top of it. Its main
feature is **MOR-TL** (*Model Order Reduction – Taylor Line search*): the
line search of each FWI iteration is evaluated on a small reduced-order model
instead of full-order propagations.

During a full-order forward, the wavefield and its first Taylor (Fréchet)
derivatives along the search direction are propagated together. Their
snapshots are orthonormalized into a reduced basis (batched Gram-Schmidt).
The operators projected on this basis define a reduced model of
`m + alpha d`, which evaluates the misfit at any step `alpha` for a fraction
of the cost of a forward.

* SEM discretization on a structured mesh of quadrilaterals, GLL quadrature
  (diagonal mass matrix), any polynomial order, absorbing boundaries and an
  optional sponge taper, numba kernels;
* MPI domain decomposition (mpi4py); shots are processed one after the other
  by all the ranks;
* adjoint-state gradient with out-of-core wavefield snapshots;
* classic FWI (steepest descent, geometric or parabolic line searches) and
  MOR-TL FWI (reduced-order line searches, basis built along the current
  direction or *fused* with the gradient's forward along the previous one);
* multi-scale inversion over successive frequency bands;
* TOML configuration and two command-line applications.

## Installation

Python ≥ 3.10 and an MPI library are required (mpi4py is built against it).

```sh
git clone <repository> utilities2D && cd utilities2D
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,plot]"
```

Dependencies: numpy, scipy, numba, mpi4py, h5py, segyio (and tomli on
Python 3.10). A serial h5py is enough: all HDF5 files are read and written by
rank 0.

On a cluster, build mpi4py against the system MPI
(`MPICC=mpicc pip install --no-binary=mpi4py mpi4py`). When running many
ranks per node, set `OMP_NUM_THREADS=1`: the solver is parallelized with MPI,
and multi-threaded BLAS calls in every rank oversubscribe the cores (with
some OpenMP BLAS builds they even crash under MPI).

## Quick start

The example in `examples/synthetic_anomaly` is self-contained. It runs in a
few minutes on one core:

```sh
cd examples/synthetic_anomaly
./run.sh            # or ./run.sh 4 for 4 MPI ranks
```

It generates a true model (vertical gradient + Gaussian anomaly) and a
starting model. It then computes the observed data and runs three inversions
over two frequency bands (5 and 8 Hz):

| case | command |
|---|---|
| observed data | `utilities2D-modeling common.toml modeling.toml` |
| classic FWI | `utilities2D-fwi ../common.toml ../fwi_classic.toml` |
| MOR-TL, basis along d_k | `utilities2D-fwi ../common.toml ../fwi_rom_current.toml` |
| MOR-TL, fused basis along d_(k-1) | `utilities2D-fwi ../common.toml ../fwi_rom_fused.toml` |

Every committed model is written as `velocityModel<n>.hdf5` (dataset
`velocity`, in the model parametrization). The misfit history goes to
`fullCostFunction.txt` and the line-search metrics to
`fwi_linesearch_metrics.txt`. Restart an inversion with
`--restart velocityModel<n>.hdf5`.

## Configuration

The applications read one or several TOML files, merged in order (a shared
file plus a case file). The input paths (`[model] file`, `[data] directory`,
`[inversion] direction_mask`) are relative to the file that sets them; outputs
go to the working directory. Unknown sections or keys are rejected.

| section | keys (default) |
|---|---|
| `[mesh]` | `lx`, `ly` (m), `nx`, `ny` (elements), `order` (2), `boundary` ("abc", "neumann", "dirichlet"), `free_surface` (false) |
| `[time]` | `t_min` (0), `t_max`, `dt`, `dt_seismo` (trace sampling), `dt_wavefield` (gradient snapshots) |
| `[source]` | `type` ("ricker2"), `frequency` |
| `[acquisition]` | `sources`, `receivers`: `{start = [x, z], end = [x, z], count = n}` or `[[x, z], ...]`; one shot per source |
| `[model]` | `file` (HDF5, `ny × nx` values in m/s), `dataset` ("velocity") |
| `[data]` | `directory` ("observed"), `pattern` ("seismoTrace_shot;5;.sgy" → `seismoTrace_shot00001.sgy`) |
| `[output]` | `traces`, `residuals` (false: export as SEG-Y), `trace_directory` |
| `[taper]` | `enabled` (false), `width` (0.1), `factor` (1.0), `in_upper` (false), `export` (false) |
| `[inversion]` | `method` ("classic" or "rom"), `parametrization` ("c", "1/c", "1/c2"), `velocity_bounds`, `bands` (["all"]), `min_depth` (0: no update above), `direction_mask` (HDF5, dataset `mask`: weight of the update per cell, e.g. around wells), `snapshot_samples_per_period` (0: every `dt_wavefield`), `debug` |
| `[optimizer]` | options of the optimizer, see below |
| `[rom]` | `epsilon` (0.01, Gram-Schmidt threshold), `buffer_size` (100), `tangent_snapshots_per_period` (10), `dyadic_cadence` (false), `rom_ranks` (0: automatic), `rom_slice_kb` (256), `basis_directory` ("phi") |

### Optimizer options

Common to the steepest-descent optimizers:

| option | default | meaning |
|---|---|---|
| `maxiter`, `miniter` | 10, 1 | iterations per frequency band |
| `line_search` | "geometric" | "geometric" (backtracking with `p1`, `p2`, `minls`, `maxls`, `nb_cf_check`, optional `wolfe_conditions`), "parabolic_slope" (one probe + the free directional slope), "parabolic3" (two probes), "parabolic_escalate" (bracket by escalation, then parabola), "parabolic_brent" (bracket, then Brent) |
| `alpha` | 1e-8 | initial step (relative to the normalized direction) |
| `escalate_factor`, `max_escalate`, `brent_tol` | 2.0, 12, 1e-2 | bracketing / Brent parameters |

Specific to MOR-TL (`method = "rom"`):

| option | default | meaning |
|---|---|---|
| `basis_direction` | "current" | "current": Frechet pass along d_k after the gradient; "previous": basis captured during the gradient's forward along d_(k-1) (one propagation less) |
| `frechet_order` | 1 | Taylor order L of the basis (0: capture-only diagnostic) |
| `gamma_min` | 0.5 | fused mode: below this correlation of d_(k-1) and d_k, fall back to a full-order line search |
| `iter_classic_prod` | `line_search` | full-order line search of the iterations without a usable basis (band starts, fallbacks) |
| `max_classic_fallback` | 3 | maximum number of such fallbacks per band |
| `basis_policy`, `plateau_check`, `taper_outward` | "always", true, true | basis reuse policy, plateau detection, zeroing of updates pushing saturated cells out of bounds |
| `curvature_correction`, `curv_probe_lo`, `curv_probe_hi` | false, 0.7, 1.5 | one extra full-order probe to recalibrate the reduced step ("3pt": three-point refit) |
| `alpha_sweep`, `eval_true_at_commit` | none, false | diagnostics: misfit sweeps along the direction, true misfit of each committed model |

`utilities2D.optim.SubspaceOptimizer` (search in a subspace of several
directions) is available from the Python API.

## Python API

```python
from mpi4py import MPI
from utilities2D.io.config import load_config
from utilities2D.cli.fwi import build_problem

cfg = load_config("common.toml", "fwi_rom_fused.toml")
problem, optimizer = build_problem(cfg, MPI.COMM_WORLD)

problem.set_band(0)
J = problem.cost_full(problem.model)                 # full-order misfit
grad, direction = problem.gradient_rom(problem.model, basis_mode="current")
J_rom = problem.cost_rom(problem.model, alpha=1e-8)  # reduced-order misfit at m + alpha d
model = optimizer.optimize(problem.model, band=0)
```

The solvers can be used on their own (`utilities2D.solvers.AcousticSolver2D`,
`AcousticSolver2DRom`, time stepping in `utilities2D.fwi.propagation`). See
`utilities2D/cli/modeling.py` for a minimal forward loop.

## Package layout

```text
utilities2D/
  sem/            GLL basis and SEM operators (numba), structured mesh, MPI decomposition
  solvers/        AcousticSolver2D (explicit time stepping, gradient accumulation)
                  AcousticSolver2DRom (Taylor recurrence, basis capture, reduced solver)
                  snapshots.py: out-of-core forward snapshots for the gradient
  acquisition/    shots, sources, receivers
  fwi/            FWIProblem (misfit, gradient, MOR-TL evaluations over all shots)
                  propagation (forward/adjoint passes of one shot), misfit
  optim/          Minimizer2D, SteepestDescentOptimizer, SteepestDescentOptimizerROM,
                  SubspaceOptimizer, line-search fits
  processing/     frequency filtering, time interpolation
  io/             TOML configuration, SEG-Y and SEP traces, SEP models
  visualization/  plotting helpers (matplotlib)
  cli/            utilities2D-modeling, utilities2D-fwi
examples/         self-contained synthetic case
tests/            unit and end-to-end tests
```

Data flow of one MOR-TL iteration (`SteepestDescentOptimizerROM`):

1. `FWIProblem.gradient_rom`: for each shot, forward (snapshots stored) →
   residual → adjoint, accumulating the gradient. In fused mode, the forward
   also propagates the Taylor tangents along d_(k-1) and captures the reduced
   basis.
2. `"current"` mode only: one Frechet pass per shot along d_k builds the basis.
3. Line search on `FWIProblem.cost_rom(x, alpha)`: reduced forwards, with the
   time loop distributed over the ranks.
4. Commit `x + alpha d`; `FWIProblem.callback` writes the model.

The per-shot reduced operators are stored in `<basis_directory>/shot_<id>/reduced.npz`.

## Tests

```sh
pytest
```

The suite contains unit tests (SEM kernels, Gram-Schmidt, reduced solver,
line searches, I/O) and end-to-end checks on a small case. They compare the
adjoint gradient with finite differences, check the consistency of the two
solvers and check that the reduced misfit follows the full-order misfit.

## License

BSD 3-Clause, see `LICENSE`. Authors are listed in `AUTHORS`.
