"""Least-squares data misfit: observed data, residuals and shot misfit."""
import collections
import os

import numpy as np
import segyio

# Observed data of a shot, already filtered and interpolated for the band.
# The same shots are evaluated at every probe of a line search, and reading
# + filtering the SEG-Y file dominates a reduced-order evaluation.
_OBS_CACHE = collections.OrderedDict()

#: Upper bound of the observed-data cache, in MB per process.
OBS_CACHE_MB = 2048.0


def read_segy_traces(filename):
    """Traces of a SEG-Y file as an (nt, ntraces) float64 array."""
    with segyio.open(filename, 'r', ignore_geometry=True) as f:
        data = np.zeros((len(f.trace[0]), len(f.trace)))
        for i in range(data.shape[1]):
            data[:, i] = f.trace[i]
    return data


class ObservedData:
    """Observed traces of one shot, processed like the simulated ones.

    Parameters
    ----------
    filename : str
        SEG-Y file of the observed traces.
    filtering : list, optional
        ``[callable, *args]`` applied as ``callable(data, *args)``.
    interpolate : list, optional
        ``[callable, *args]`` applied after the filtering.
    cache : bool
        Keep the processed traces in a per-process LRU cache bounded by
        :data:`OBS_CACHE_MB`.
    """

    def __init__(self, filename, filtering=None, interpolate=None, cache=False):
        self.observation_data = filename
        self.filter = filtering
        self.interpolate = interpolate
        self.cache = cache

    def processed(self):
        """Observed data, filtered and interpolated as requested."""
        key = None
        if self.cache:
            st = os.stat(self.observation_data)
            fkey = None if self.filter is None else (getattr(self.filter[0], "__name__", ""),) + tuple(map(str, self.filter[1:]))
            ikey = None if self.interpolate is None else (getattr(self.interpolate[0], "__name__", ""),) + tuple(map(str, self.interpolate[1:]))
            key = (self.observation_data, st.st_mtime_ns, st.st_size, fkey, ikey)
            hit = _OBS_CACHE.get(key)
            if hit is not None:
                _OBS_CACHE.move_to_end(key)
                return hit

        data = read_segy_traces(self.observation_data)

        if self.filter is not None:
            filtering, *fargs = self.filter
            data = filtering(data, *fargs)

        if self.interpolate is not None:
            interpolate, *args = self.interpolate
            data = interpolate(data, *args)

        if key is not None:
            data = np.ascontiguousarray(data)
            data.flags.writeable = False
            _OBS_CACHE[key] = data
            limit = OBS_CACHE_MB * 2 ** 20
            while len(_OBS_CACHE) > 1 and sum(v.nbytes for v in _OBS_CACHE.values()) > limit:
                _OBS_CACHE.popitem(last=False)
        return data

    def residual(self, simulated_data):
        """Observed minus simulated data (same time sampling)."""
        return self.processed() - simulated_data


def shot_misfit(residual, dt):
    """Least-squares misfit of one shot, 1/2 * dt * sum_r ||residual_r||^2."""
    partial_cost = 0
    for i in range(residual.shape[1]):
        partial_cost += np.linalg.norm(residual[:, i])**2
    return dt * partial_cost / 2
