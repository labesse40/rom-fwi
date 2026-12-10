"""Out-of-core storage of forward wavefield snapshots for the FWI gradient.

The gradient needs the forward wavefield every ``dt_wavefield`` during the
backward pass, read back once in reverse order. Each rank appends the
snapshots of one shot to a single raw binary file, reads them back by offset
and deletes the file once every snapshot has been consumed. Keeping one file
per (rank, shot) instead of one file per snapshot avoids saturating the
metadata server of parallel file systems.

Snapshots are stored in the dtype of the wavefield (float32) and returned as
float64.
"""
import os

import numpy as np


class SnapshotStore:
    """Per-rank binary store of wavefield snapshots, keyed by (shot, cycle)."""

    def __init__(self, directory, rank):
        self.directory = directory
        self.rank = rank
        self._index = {}    # key -> (path, offset, count, dtype)
        self._pending = {}  # path -> number of snapshots not yet consumed
        self._writers = {}
        self._readers = {}

    def _path(self, shot_id):
        return os.path.join(self.directory, f"rank{self.rank}", f"P_shot{shot_id}.bin")

    def write(self, shot_id, cycle, field):
        path = self._path(shot_id)
        f = self._writers.get(path)
        if f is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # First snapshot of this shot: truncate any stale file.
            f = self._writers[path] = open(path, "wb")
        data = np.ascontiguousarray(field)
        self._index[(shot_id, cycle)] = (path, f.tell(), data.size, data.dtype)
        self._pending[path] = self._pending.get(path, 0) + 1
        f.write(data.tobytes())

    def pop(self, shot_id, cycle):
        """Return the snapshot as float64 and release it; the file is removed
        once all the snapshots of the shot have been read."""
        path, offset, count, dtype = self._index.pop((shot_id, cycle))
        w = self._writers.pop(path, None)
        if w is not None:  # end of the forward pass of this shot
            w.close()
        f = self._readers.get(path)
        if f is None:
            f = self._readers[path] = open(path, "rb")
        f.seek(offset)
        data = np.fromfile(f, dtype=dtype, count=count).astype(np.float64)
        self._pending[path] -= 1
        if self._pending[path] == 0:
            del self._pending[path]
            self._readers.pop(path).close()
            os.remove(path)
        return data
