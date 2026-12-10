"""utilities2D: 2D acoustic spectral-element modeling and full-waveform
inversion (FWI) with reduced-order (MOR-TL) line searches.

Subpackages
-----------
sem           spectral-element kernels, mesh and MPI domain decomposition
solvers       acoustic SEM solver and its reduced-order (MOR-TL) extension
acquisition   2D acquisition geometry (shots, sources, receivers)
fwi           FWI problem: misfit, forward/adjoint propagation, gradient
optim         steepest-descent optimizers and line searches
processing    signal processing (frequency filtering, interpolation)
io            configuration files, models and seismic traces (SEG-Y, SEP)
visualization plotting helpers
cli           command-line entry points (modeling, FWI)
"""

__version__ = "1.0.0"
