from mpi4py import MPI

import numpy as np


class MpiDecomposition:

    def __init__(self, comm):
        self.comm = comm
        self.rank = comm.Get_rank()  # Rank (identifier) of this process
        self.size = comm.Get_size()  # Total number of processes

        self.proc_x, self.proc_y = self.decompose_domain_mpi()
        self.pos_x = self.rank % self.proc_x
        self.pos_y = self.rank // self.proc_x

        self.neighbors, self.ghost_layers_left_right, self.ghost_layers_up_down = self.get_neighbors()


    def decompose_domain_mpi(self):
        size = self.size
        factors = [(i, size // i) for i in range(1, size + 1) if size % i == 0]
        best_factor = min(factors, key=lambda x: abs(x[0] - x[1]))
        return best_factor


    def get_neighbors(self):
        neighbors = {}
        ghost_layers_left_right = 0
        ghost_layers_up_down = 0
        pos_x = self.pos_x
        pos_y = self.pos_y
        rank = self.rank
        proc_x = self.proc_x
        proc_y = self.proc_y

        if pos_y > 0:
            neighbors['left'] = rank - proc_x
            ghost_layers_left_right += 1
        else:
            neighbors['left'] = MPI.PROC_NULL  # No left neighbor
        if pos_y < proc_y - 1:
            neighbors['right'] = rank + proc_x
            ghost_layers_left_right += 1
        else:
            neighbors['right'] = MPI.PROC_NULL  # No right neighbor
        if pos_x > 0:
            neighbors['up'] = rank - 1
            ghost_layers_up_down += 1
        else:
            neighbors['up'] = MPI.PROC_NULL  # No up neighbor
        if pos_x < proc_x - 1:
            neighbors['down'] = rank + 1
            ghost_layers_up_down += 1
        else:
            neighbors['down'] = MPI.PROC_NULL  # No down neighbor

        if pos_y > 0 and pos_x > 0:
            neighbors['up-left'] = rank - proc_x - 1
        else:
            neighbors['up-left'] = MPI.PROC_NULL  # No up-left neighbor
        if pos_y < proc_y - 1 and pos_x > 0:
            neighbors['up-right'] = rank + proc_x - 1
        else:
            neighbors['up-right'] = MPI.PROC_NULL  # No up-right neighbor
        if pos_x < proc_x - 1 and pos_y > 0 :
            neighbors['down-left'] = rank - proc_x + 1
        else:
            neighbors['down-left'] = MPI.PROC_NULL  # No down-left neighbor
        if pos_x < proc_x - 1 and pos_y < proc_y - 1:
            neighbors['down-right'] = rank + proc_x + 1
        else:
            neighbors['down-right'] = MPI.PROC_NULL  # No down-right neighbor

        return neighbors, ghost_layers_left_right, ghost_layers_up_down


    # (send tag, receive tag) per direction. Matched with the opposite
    # direction on the peer (left sends 0 and receives 1, right the other way
    # round; corners are paired the same way).
    TAGS = {
        'left': (0, 1), 'right': (1, 0),
        'up': (2, 3), 'down': (3, 2),
        'up-left': (4, 5), 'down-right': (5, 4),
        'up-right': (6, 7), 'down-left': (7, 6),
    }

    def _sync_state(self, grid, subdomain):
        """Contiguous send/receive buffers and index arrays of one node exchange.

        Built once per (dtype, ghost layout) and reused for every time step. The
        previous implementation sent ``grid[index_array]`` as a pickled ndarray,
        i.e. one serialisation per direction per step, and had to keep every
        request alive until it completed because the pickled payload owned the
        buffer; typed contiguous buffers have no such lifetime and let all eight
        exchanges be posted before any of them is waited on.
        """
        dtype = np.dtype(grid.dtype)
        state = getattr(subdomain, "_mpi_sync_cache", None)
        if state is None:
            state = subdomain._mpi_sync_cache = {}
        cached = state.get(dtype.str)
        if cached is not None:
            return cached

        mpi_type = {np.dtype(np.float32).str: MPI.FLOAT,
                    np.dtype(np.float64).str: MPI.DOUBLE}.get(dtype.str)
        if mpi_type is None:
            raise TypeError(f"synchronize: unsupported wavefield dtype {dtype}")

        buffers = {}
        for direction in self.TAGS:
            send_idx = np.ascontiguousarray(subdomain.send_nodes[direction], dtype=np.intp)
            ghost_idx = np.ascontiguousarray(subdomain.ghost_nodes[direction], dtype=np.intp)
            buffers[direction] = (send_idx, ghost_idx,
                                  np.empty(send_idx.size, dtype=dtype),
                                  np.empty(ghost_idx.size, dtype=dtype))
        cached = (mpi_type, buffers)
        state[dtype.str] = cached
        return cached

    def synchronize(self, grid, subdomain):
        """Exchange the ghost nodes of ``grid`` with the neighbours, in place.

        Returns the same array (the ghost entries have been overwritten), so a
        caller holding a reference needs no copy back.
        """
        # One rank holds the whole domain: no neighbour, nothing to exchange,
        # and the previous form paid a collective Barrier per time step for it.
        if self.size == 1:
            return grid

        comm = self.comm
        neighbors = self.neighbors
        mpi_type, buffers = self._sync_state(grid, subdomain)

        requests = []
        pending = []
        for direction, neighbor in neighbors.items():
            if neighbor == MPI.PROC_NULL:
                continue
            send_idx, ghost_idx, send_buf, recv_buf = buffers[direction]
            send_tag, recv_tag = self.TAGS[direction]
            np.take(grid, send_idx, out=send_buf)
            requests.append(comm.Isend([send_buf, mpi_type], dest=neighbor, tag=send_tag))
            requests.append(comm.Irecv([recv_buf, mpi_type], source=neighbor, tag=recv_tag))
            pending.append((ghost_idx, recv_buf))
        # Typed buffers stay valid until the exchange completes, so every
        # neighbour can be served concurrently and no Barrier is needed:
        # Waitall already guarantees that each send has been consumed.
        MPI.Request.Waitall(requests)
        for ghost_idx, recv_buf in pending:
            grid[ghost_idx] = recv_buf

        return grid
