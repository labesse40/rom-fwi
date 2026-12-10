"""Spectral-element discretization: GLL basis and operators, structured mesh
and MPI domain decomposition."""
from .mesh import Domain, Subdomain
from .partition import MpiDecomposition
