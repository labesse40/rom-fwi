import os
import numpy as np
import scipy.linalg
from mpi4py import MPI

from ..sem.kernels import build_mass_acoustic_sem, build_damping_sem

from .acoustic import AcousticSolver2D, diagonal_or_none


def shifted_reduced(base, pert, alpha):
    """base + alpha * pert for one direction (pert (N, N), scalar alpha) or
    base + sum_i alpha_i pert_i for a subspace (pert (n, N, N), alpha (n,))."""
    pert = np.asarray(pert)
    if pert.ndim == 3:
        a = np.broadcast_to(np.asarray(alpha, dtype=np.float64).reshape(-1), (pert.shape[0],))
        return base + np.tensordot(a, pert, axes=1)
    return base + float(np.asarray(alpha).reshape(-1)[0]) * pert


def reduced_row_operators(M, S, Src, dt, r0, r1):
    """Rows r0:r1 of the one-step propagator of the reduced leapfrog scheme.

    The reduced scheme (stiffness = identity in the R-orthonormal basis)
        (M + dt/2 S) a2 = 2 M a1 - dt^2 a1 - (M - dt/2 S) a0 + dt^2 Src^T s
    is rewritten a2 = A [a1; a0] + B s, with
        A = inv(M + dt/2 S) [2M - dt^2 I, -(M - dt/2 S)],  B = dt^2 inv(M + dt/2 S) Src^T.
    Only the requested rows are formed: rows of the inverse are the solutions
    of the transposed system for the unit vectors e_r0..e_r1-1.
    """
    N = M.shape[0]
    n = r1 - r0
    lu = scipy.linalg.lu_factor(M + 0.5 * dt * S, check_finite=False)
    E = np.zeros((N, n))
    E[r0 + np.arange(n), np.arange(n)] = 1.0
    X = scipy.linalg.lu_solve(lu, E, trans=1, check_finite=False).T
    XM = X @ M
    A = np.empty((n, 2 * N))
    A[:, :N] = 2.0 * XM - dt * dt * X
    A[:, N:] = 0.5 * dt * (X @ S) - XM
    B = dt * dt * (X @ np.atleast_2d(Src).T)
    return A, B


def receiver_samples(min_time_sim, max_time, dt, dt_seismo):
    """Seismogram index recorded after each time step of forward2D, or -1.

    Reproduces the float time accumulation of forward2D/forward2Donestep
    (time = min_time_sim, then time += dt), including its ``time >= 0`` test:
    when min_time_sim < 0, the accumulated time at t = 0 can be slightly
    negative and the sample at t = 0 is then not recorded, in the full-order
    and in the reduced evaluations alike."""
    c0 = int(round(min_time_sim / dt))
    c1 = int(round(max_time / dt))
    ratio = int(round(dt_seismo / dt))
    samples = np.full(max(c1 - c0, 0), -1, dtype=np.int64)
    time = min_time_sim
    for i in range(c1 - c0):
        if (not (int(round(time / dt)) % ratio)) and time >= 0.0:
            samples[i] = int(round(time / dt_seismo))
        time += dt
    return samples


def reduced_forward_loop(A, B, Rloc, source, samples, nts, counts, displs, comm):
    """Reduced time loop, rows of the state distributed over ``comm``.

    Each rank advances its rows (A, B: rows of the propagator) and the full
    state is rebuilt by one Allgatherv per time step. Step i uses source[i]
    and, if samples[i] >= 0, its state is recorded as seismogram sample
    samples[i] (receiver_samples). The states are kept for the local rows
    only, and the returned partial seismogram Rloc @ H (receivers x local
    rows) must be summed over the ranks. Returns an (nts, nrcv) array.
    """
    rank = comm.Get_rank()
    N = int(sum(counts))
    r0, r1 = displs[rank], displs[rank] + counts[rank]
    x = np.zeros(2 * N)
    an2 = np.empty(N)
    loc = np.empty(r1 - r0)
    H = np.zeros((r1 - r0, nts))
    single = comm.Get_size() == 1
    spec = [an2, (list(counts), list(displs)), MPI.DOUBLE]
    for i, k in enumerate(samples):
        np.dot(A, x, out=loc)
        loc += B @ source[i]
        if single:
            an2[:] = loc
        else:
            comm.Allgatherv(loc, spec)
        x[N:] = x[:N]
        x[:N] = an2
        if 0 <= k < nts:
            H[:, k] = loc
    return (Rloc @ H).T


class AcousticSolver2DRom(AcousticSolver2D):
    """
    Acoustic Spectral Elements (SEM) 2D solver.

    Based on the work of: Julien Besset - 2024

    It contains all methods to run a 2D AcousticSEM simulation using a python solver.

    Attributes
    -----------
        dt : float
            Time step for simulation
        min_time : float
            Minimum time considered in the simulation
        max_time : float
            Maximum time considered in the simulation
        dt_seismo : float
            Time step to save pressure for seismic trace
        dt_wavefield : float
            Time step to save fields
        source_type : str
            Type of source
        source_freq : float
            Frequency of the source
        solver_name : str
            Name of solver
            Fixed to SEM2D
        solver_type : str
            Type of process using the solver
            Default is `modelling`
            Options are `modelling`/`modeling` or `inversion`/`fwi`
        L : list or float
            Size of the domain in meters
        Nxy : list or int
            Number of elements in x and y directions
        K : int
            Polynomial order of the elements
        bound : str
            Boundary conditions
        first_init : bool
            Flag for initialize or reinitialize
        is_init : bool
            Flag indicating if the solver is initialized
        min_time_sim : float
            Adjusted minimum simulation time
        max_time_sim : float
            Adjusted maximum simulation time
        mpi : MpiDecomposition
            MPI decomposition object for parallel processing
        subdomain : Subdomain
            Subdomain object representing the local computational domain
        M : csc_matrix
            Mass matrix
        Mterm : csc_matrix
            Mass term matrix (used in inversion or FWI)
        R : csc_matrix
            Stiffness matrix
        S : csc_matrix
            Damping matrix
        source_value : ndarray
            Source values for the simulation
        PAtRecvs : ndarray
            Pressure values at receiver locations (seismogram)
        Pn0 : ndarray
            Wavefield at the previous time step
        Pn1 : ndarray
            Wavefield at the current time step
        Pn2 : ndarray
            Wavefield at the next time step
        Padj : ndarray
            Adjoint wavefield (used in inversion or FWI)
        grad : ndarray
            Gradient (used in inversion or FWI)
        modelparametrization : str
            Model parametrization type ("c", "1/c", or "1/c^2")
    """

    def __init__(self,
                 dt=None,
                 min_time=0.0,
                 max_time=None,
                 dt_seismo=None,
                 dt_wavefield=None,
                 source_type=None,
                 source_freq=None,
                 solver_name="SEM2DROM",
                 solver_type="modelling",
                 L=None,
                 Nxy=None,
                 K=None,
                 bound="neumann",
                 freesurface=False,
                 order_frechet=0,
                 order_gs=-1,
                 epsilon_gs=0.01,
                 buffer_size_gs=100,
                 tangent_snapshots_per_period=10.0,
                 dyadic_cadence=False,
                 rom_ranks=0,
                 rom_slice_kb=256.0,
                 basis_directory="phi",
                 **kwargs):
        """
        Parameters
        ----------
            dt : float
                Time step for simulation
            min_time : float
                Starting time of simulation
                Default is 0
            max_time : float
                End Time of simulation
            dt_seismo : float
                Time step to save pressure for seismic trace
            dt_wavefield : float
                Time step to save fields
            source_type : str
                Type of source
                Default is None
            source_freq : float
                Frequency of the source
                Default is None
            solver_name : str
                Name of solver
                Fixed to SEM2D
            solver_type : str
                Type of process using the solver
                Default is `modelling`
            L : 2-element list of floats or a float
                Size (in meters) of the domain
                Default is None
            Nxy : 2-element list of ints or an int
                Number of elements in x and y directions
                Default is None
            K : int
                Polynomial order of the elements
                Default is None
            bound : str
                Boundary conditions
                Default is neumann
            freesurface : bool
                Whether or not to use free surface boundary conditions on upper boundary
                Default is False
            order_frechet : int
                Taylor order L of the Frechet recurrence (0: plain forward)
            order_gs : int
                Highest order captured in the reduced basis (-1: no capture)
            epsilon_gs : float
                Gram-Schmidt acceptance threshold of a snapshot
            buffer_size_gs : int
                Number of snapshots orthogonalized together
            tangent_snapshots_per_period : float
                Tangent snapshots captured per period of the band frequency
            dyadic_cadence : bool
                Double an order's capture stride (up to 16x) after a buffer
                flush accepting less than 5% of its candidates
            rom_ranks : int
                Ranks used by the distributed reduced loop (0: automatic,
                from rom_slice_kb)
            rom_slice_kb : float
                Target size of each rank's slice of the reduced propagator
            basis_directory : str
                Directory of the per-shot reduced operators
                (<basis_directory>/shot_<id>/reduced.npz)
            **kwargs : dict
                Additional keyword arguments
                Default is None
        """

        super().__init__(dt,
                         min_time,
                         max_time,
                         dt_seismo,
                         dt_wavefield,
                         source_type,
                         source_freq,
                         solver_name,
                         solver_type,
                         L,
                         Nxy,
                         K,
                         bound,
                         freesurface,
                         **kwargs)

        self.order_frechet = order_frechet
        self.n_directions = 1
        self.order_gs = order_gs
        self.epsilon_gs = epsilon_gs
        self.buffer_size = buffer_size_gs
        self.alpha = 0
        self.solver_rom = False
        self.rom_root = True
        self.tangent_snapshots_per_period = tangent_snapshots_per_period
        self.dyadic_cadence = dyadic_cadence
        self.rom_ranks = rom_ranks
        self.rom_slice_kb = rom_slice_kb
        self.basis_directory = basis_directory


    def __repr__(self):
        string_list = []
        string_list.append("Solver name : " + self.solver_name + "\n")
        string_list.append("Process using solver : " + self.solver_type + "\n")
        string_list.append("dt : " + str(self.dt) + "\n")
        string_list.append("max_time : " + str(self.max_time) + "\n")
        string_list.append("dt_seismo : " + str(self.dt_seismo) + "\n")
        rep = ""
        for string in string_list:
            rep += string

        return rep



    def set_reduced_model(self, comm):
        """Switch the current shot to its reduced model at ``self.alpha``.

        The reduced operators and the projected source/receiver rows were
        summed over the ranks when the basis was written
        (write_reduced_matrices); run_reduced_forward loads them and advances
        the reduced system, distributed over the ranks."""
        self.rom_root = comm is None or comm.Get_rank() == 0


    def execute(self, timesample=0, dirflag="forward", comm=None):
        """
        Executes a single time step of the 2D acoustic solver.

        This method performs the following steps:
        1. Constructs the source term vector for the current time step.
        2. Updates the past wavefield values to prepare for the next time step.
        3. Solves the linear system to compute the wavefield at the next time step.
        4. Updates the wavefield with the computed solution.
        5. Handles forward or backward propagation based on the `dirflag` parameter.

        Parameters:
        -----------
        timesample : int
            The current time step index for the simulation.
        dirflag : str
            Direction of propagation. Must be either "forward" or "backward".
        """
        # Check the size of the source value

        max_cycle = int(round((self.max_time-self.min_time_sim)/self.dt))
        if not self.solver_rom:
            super().execute(timesample, dirflag, comm)
            timesample -= int(np.round(self.min_time_sim/self.dt))

            # The order-0 capture must be forward-only: the backward pass
            # (backward2Donestep) also reaches here with the adjoint field
            # in Pn2, and capturing it would corrupt the basis with adjoint
            # snapshots (and re-trigger create_final_basis mid-backward).
            if self.order_gs >= 0 and "forward" in dirflag.lower() and (timesample % int(self.capture_base[0]*self.capture_mul[0]) == 0 or timesample+2 == max_cycle):
                self.buffer_rom[0, self.buffer_iter[0], :] = self.Pn2[:]
                self.buffer_time_index[0, self.buffer_iter[0]] = timesample + 2
                self.buffer_iter[0] +=1
                if (self.buffer_iter[0]>0 and self.buffer_iter[0]%self.buffer_size==0) or timesample+2 == max_cycle:
                    self.gram_schmidt_mpi_buffer(0, comm)
                    self.buffer_iter[0] = 0
                    self.buffer_rom[0,:,:] = 0.0


            if "forward" in dirflag.lower() and self.order_frechet>0:
                dt2 = self.dt**2
                multi = self.n_directions > 1
                for f in range(self.n_tangents):
                    # expanded matvec form: no sparse combination built per step
                    # (the (f+1)*Mp product also scaled a sparse matrix before)
                    # Several directions (L=1): tangent f is the first
                    # derivative along direction f, fed by the state.
                    if f==0 or multi:
                        d_p = self.Pn2 - 2*self.Pn1 + self.Pn0
                    else:
                        d_p = self.Pfn2[f-1,:] - 2*self.Pfn1[f-1,:] + self.Pfn0[f-1,:]
                    # Fused mass-matvec (same identity as the main step):
                    # M @ (2*Pfn1 - Pfn0) replaces 2*(M@Pfn1) - (M@Pfn0).
                    self._Ptmp[:] = 2.0 * self.Pfn1[f,:]
                    self._Ptmp -= self.Pfn0[f,:]
                    rhs = self.Mdiag * self._Ptmp if self.Mdiag is not None else self.M @ self._Ptmp
                    rhs -= dt2 * (self.R @ self.Pfn1[f,:])
                    rhs += 0.5*self.dt * (self.S @ self.Pfn0[f,:])
                    Mpd = self.MpDiagList[f if multi else 0]
                    Mpf = Mpd * d_p if Mpd is not None else (self.MpList[f] if multi else self.Mp) @ d_p
                    if multi:
                        rhs -= Mpf
                    else:
                        rhs -= (f+1) * Mpf

                    self.Pfn2[f,:] = self.solve(rhs)
                    if self.freesurface:
                        # Apply free surface condition if needed
                        self.Pfn2[f,self.subdomain.upper_nodes] = 0.0

                    self.Pfn2[f,:] = self.mpi.synchronize(self.Pfn2[f,:], self.subdomain)
                    if self.order_gs >= (1 if multi else f+1) and (timesample % int(self.capture_base[f+1]*self.capture_mul[f+1]) == 0 or timesample+2 == max_cycle):
                        self.buffer_rom[f+1, self.buffer_iter[f+1], :] = self.Pfn2[f,:]
                        self.buffer_time_index[f+1, self.buffer_iter[f+1]] = timesample + 2
                        self.buffer_iter[f+1] += 1
                        if (self.buffer_iter[f+1]>0 and self.buffer_iter[f+1]%self.buffer_size==0) or timesample+2 == max_cycle:
                            self.gram_schmidt_mpi_buffer(f+1, comm)
                            self.buffer_iter[f+1] = 0
                            self.buffer_rom[f+1,:,:] = 0.0

            # Final basis + reduced matrices at the last forward step,
            # OUTSIDE the Taylor block: it must also fire for an L=0
            # capture-only pass (order_frechet == 0, order_gs >= 0), where
            # no Taylor recurrence runs. The dirflag guard keeps the
            # backward pass from re-triggering it (its time loop also
            # visits timesample+2 == max_cycle).
            if timesample+2 == max_cycle and self.order_gs >= 0 and "forward" in dirflag.lower():
                self.create_final_basis(comm)
                self.write_reduced_matrices(comm)

        else:
            raise RuntimeError("Reduced-order forwards run through run_reduced_forward (forward_pass).")

    def init_basis_capture(self):
        """Allocate the snapshot-capture state that builds the reduced
        basis, for the current order_frechet/order_gs settings.

        Direction-independent: neither the perturbation field nor the
        Taylor matrices Mp/Sp are touched here. set_direction_frechet calls
        this once the direction is installed; capture-only passes (L=0,
        no Taylor recurrence) call it directly with no direction at all.

        Local (owned-columns) basis layout: every GS inner product and
        every reduced-matrix assembly only ever reads the owned columns
        (v[nodes] . w[nodes] + allreduce), so storing the basis full
        width with ghost values cost np times the memory and np times
        the GEMV flops for contributions that were masked to zero
        anyway. phi_frechet rows and self.phi now have one column per
        exclusively-owned node. buffer_rom keeps the full width: its
        candidates come from the live ghost-synchronized fields and the
        R-matvec needs valid ghost values (gram_schmidt_mpi_buffer
        compacts to owned columns per buffer).
        """
        self.size_phi = 50
        n_own = self.subdomain.nodes_list.size
        self.phi = np.zeros((0, n_own), dtype=np.float32)
        self.size_rom_frechet = np.zeros(self.n_tangents+1, dtype=np.int64)
        self.buffer_rom = np.zeros((self.n_tangents+1, self.buffer_size, self.subdomain.nx*self.subdomain.ny), dtype=np.float32)
        self.buffer_time_index = np.zeros((self.n_tangents+1, self.buffer_size), dtype=np.int64)
        self.buffer_iter = np.zeros(self.n_tangents+1, dtype=np.int64)
        self.phi_frechet = np.zeros((self.n_tangents+1, self.size_phi , n_own), dtype=np.float32)
        self.snapshots_time = np.zeros((self.n_tangents+1, self.size_phi), dtype=np.int64)
        # Tangent snapshots per period of the band frequency (typically
        # 10). The tangent part of the basis grows linearly with it while
        # the located minimizer does not change down to 2.5 (Marmousi
        # model, 3 and 15 Hz).
        self.irom = max(1, int(round(1/self.maxfreq/self.tangent_snapshots_per_period/self.dt)))
        self.capture_base = np.full(self.n_tangents+1, 20, dtype=np.int64)
        if self.order_frechet > 0:
            self.capture_base[1:] = self.irom
        self.capture_mul = np.ones(self.n_tangents+1, dtype=np.int64)

    @property
    def n_tangents(self):
        """Tangent fields propagated by the Frechet pass: the Taylor orders
        1..L along one direction, or one first-order tangent per direction
        of a subspace (several direction files, L=1)."""
        if self.order_frechet == 0:
            return 0
        n = getattr(self, "n_directions", 1)
        return n if n > 1 else self.order_frechet

    def _set_perturbation_operators(self, directions):
        """Mass and damping perturbation operators (Mp, Sp) of the model
        along each direction (global arrays), each scaled to max-abs 1."""
        self.n_directions = max(1, len(directions))
        self.MpList, self.SpList = [], []
        model2 = self.velocity.reshape((self.subdomain.Iy,self.subdomain.Ix)).T
        for grad in directions:
            grad = np.asarray(grad, dtype=np.float64)
            self.perturbation = grad[self.subdomain.glob_elems]/max(abs(grad))

            model1 = self.perturbation.reshape((self.subdomain.Iy,self.subdomain.Ix)).T
            self.MpList.append(build_mass_acoustic_sem(self.subdomain, model1))
            self.SpList.append(build_damping_sem(self.subdomain, 0.5 * model1[:,:] * model2[:,:]))
        self.MpDiagList = [diagonal_or_none(Mp) for Mp in self.MpList]
        if directions:
            self.Mp, self.Sp = self.MpList[0], self.SpList[0]

    @staticmethod
    def _direction_list(directions):
        """None, one global array or a sequence of global arrays -> list."""
        if directions is None:
            return []
        if isinstance(directions, np.ndarray) and directions.ndim == 1:
            return [directions]
        return list(directions)

    def reproject_direction(self, directions, comm):
        """Re-project the reduced perturbation matrices of the CURRENT basis
        on other direction(s) and rewrite phi/shot_<id>/reduced.npz.

        No propagation: the basis (self.phi, kept from the last capture) and
        the full-order operators of the same model are reused; only Mp and Sp,
        linear in the direction, are rebuilt and projected. Used to search
        along d_k with a basis captured along d_{k-1} during the gradient."""
        if self.phi.shape[0] == 0:
            raise RuntimeError("reproject_direction: no basis has been captured.")
        self._set_perturbation_operators(self._direction_list(directions))
        self.write_reduced_matrices(comm)

    def set_direction_frechet(self, directions, comm=None):
        """
        Update the direction of perturbation for Frechet derivate computation

        Parameters
        ----------
            directions : numpy.ndarray, sequence of numpy.ndarray or None
                Global direction(s) of perturbation (one value per cell).
                Several directions require order_frechet == 1 (one
                first-order tangent per direction). None is only valid when
                order_frechet == 0 (no Taylor recurrence to feed): the
                capture state is then allocated without a direction.
        """
        files = self._direction_list(directions)
        if len(files) > 1 and self.order_frechet != 1:
            raise ValueError("Several Frechet directions require order_frechet == 1.")
        self._set_perturbation_operators(files)

        if self.order_frechet > 0 and files:
            self.Pfn0 = np.zeros((self.n_tangents, self.subdomain.nx*self.subdomain.ny), dtype=np.float32)
            self.Pfn1 = np.zeros((self.n_tangents, self.subdomain.nx*self.subdomain.ny), dtype=np.float32)
            self.Pfn2 = np.zeros((self.n_tangents, self.subdomain.nx*self.subdomain.ny), dtype=np.float32)
        elif self.order_frechet > 0:
            raise ValueError("You must provide a direction to compute the Frechet derivative.")

        self.init_basis_capture()

    def compute_src_and_rcv_constants(self, sources_coords=[], receivers_coords=[], comm=None):

        # In ROM mode the projected rows are loaded by run_reduced_forward.
        if not self.solver_rom:
            self.precompute_rcv(receivers_coords)
            self.precompute_src(sources_coords)


    def reset_wavefields(self, resetall=False):
        """
        Resets the wavefields used in the simulation.

        This method reinitializes the arrays representing the wavefields at
        different time steps (Pn0, Pn1, Pn2) to zero. If `resetall` is True,
        it also resets the adjoint wavefield (Padj) and the gradient (grad) to zero.
        """

        if not self.solver_rom:

            # The parent zeroes Pn0/Pn1/Pn2 together with their float64
            # mirrors and clears F; this override previously repeated the
            # wavefield and F clearing by hand, which left the mirrors stale.
            super().reset_wavefields(resetall)

            if self.order_frechet>0:
                self.Pfn0[:,:] = 0.0
                self.Pfn1[:,:] = 0.0
                self.Pfn2[:,:] = 0.0


    def update_past_wavefield(self):
        """
        Updates the past wavefield values for the simulation.

        This method shifts the wavefield arrays to prepare for the next time step
        in the simulation. Specifically, it moves the current wavefield (Pn1) to
        the past wavefield (Pn0) and the future wavefield (Pn2) to the current
        wavefield (Pn1).

        Attributes:
        -----------
        Pn0 : numpy.ndarray
            The wavefield at the previous time step.
        Pn1 : numpy.ndarray
            The wavefield at the current time step.
        Pn2 : numpy.ndarray
            The wavefield at the next time step.
        """

        if not self.solver_rom:
            # Rotation of Pn0/Pn1/Pn2 together with their float64 mirrors
            # (see AcousticSolver2D.update_past_wavefield). The ROM-specific
            # arrays Pfn0/Pfn1/Pfn2 are plain copies: the Taylor recurrence
            # reads the three of them in the same step.
            super().update_past_wavefield()

            if self.order_frechet>0:
                self.Pfn0[:,:] = self.Pfn1[:,:]
                self.Pfn1[:,:] = self.Pfn2[:,:]



    def get_pressure_at_receivers(self, comm=None):
        """Full-order: owner-based gather of the parent class. ROM: the
        traces were summed on rank 0 by run_reduced_forward; broadcast
        them so that every rank returns the same complete seismogram."""
        if not self.solver_rom or comm is None:
            return super().get_pressure_at_receivers(comm)
        comm.Bcast(self.PAtRecvs, root=0)
        return self.PAtRecvs.copy()


    # Blocking size for the packed (BLAS-2) Gram-Schmidt kernels below.
    # Rows per blocked GEMV; scratch stays ~64 * nx * 8 bytes.
    GS_BLOCK = 64

    def _r_matvec_owned(self, Vloc, comm=None):
        """(R v)[owned columns] for row-wise local vectors.

        Rows of ``Vloc`` live on this rank's exclusively-owned columns
        only; the ghost values of the underlying global vectors are
        defined by their owners and fetched with the standard halo
        exchange, so the global R-matvec restricted to owned rows is
        exact. At one rank (owned columns = all columns) this is a plain
        ``R.dot`` and no exchange happens.
        """
        nodes = self.subdomain.nodes_list
        nxg = self.subdomain.nx * self.subdomain.ny
        n_own = Vloc.shape[1]
        out = np.empty((Vloc.shape[0], n_own), dtype=np.float64)
        full = n_own == nxg
        vfull = None if full else np.zeros(nxg)
        for i in range(Vloc.shape[0]):
            if full:
                out[i] = self.R.dot(Vloc[i])
            else:
                vfull[:] = 0.0
                vfull[nodes] = Vloc[i]
                vsync = self.mpi.synchronize(vfull, self.subdomain)
                out[i] = self.R.dot(vsync)[nodes]
        return out

    def gram_schmidt_mpi_buffer(self, order, comm):
        """Batched R-weighted Gram-Schmidt (CGS2) on the snapshot buffer.

        Semantics identical to the scalar reference: candidates are
        processed in buffer order, each tested with the same relative
        epsilon_gs rule against the stored basis AND the already-accepted
        candidates of this buffer; accepted residuals are normalized in
        the R-metric and stored (float32-quantized row, as before).

        The work is restructured to take the collectives and the BLAS
        traffic off the per-candidate path:

        * one sparse R-matvec per candidate (local cost), then one
          compaction to the owned columns;
        * per buffer: ONE allreduce for the candidate S-norms, ONE
          (m x nb) GEMM + allreduce against the stored basis, ONE
          (nb x nb) candidate Gram + allreduce;
        * the sequential acceptance test runs on that Gram algebra --
          classical GS in exact arithmetic, same predicate;
        * accepted residuals are materialized from the actual vectors
          and get one immediate reorthogonalization pass (CGS2; Giraud
          et al.) against the stored basis, then a Cholesky QR of the
          block itself, batched as one more GEMM + allreduce. This
          replaces the old periodic full reorthogonalization sweeps
          (O(m^2 n) each), which dominated the build cost at scale; the
          final MGS in create_final_basis remains the end-of-build
          safety pass.

        Rows are stored in the local (owned-columns) layout; only the
        owned part of every inner product is ever read, matching the
        nodes-restricted dots of the reference exactly.
        """
        nodes = self.subdomain.nodes_list
        nb = int(self.buffer_iter[order])
        if nb == 0:
            return  # buffer_iter is identical on all ranks: safe to skip
        m = int(self.size_rom_frechet[order])
        n_own = self.phi_frechet.shape[2]

        # ---- R-products of the buffered candidates, compacted to owned
        # columns (ghosts are valid in the live fields the buffer was
        # filled from; only the owned rows of R v are ever needed)
        V = self.buffer_rom[order, :nb]                      # (nb, nx_glob) f32
        W_loc = np.empty((nb, n_own), dtype=np.float64)
        vfull = np.empty(V.shape[1], dtype=np.float64)
        for i in range(nb):
            vfull[:] = V[i]                                  # f32 -> f64
            W_loc[i] = self.R.dot(vfull)[nodes]
        V_loc = V[:, nodes].astype(np.float64)              # (nb, n_own)

        # ---- batched collectives (three per buffer, not one per candidate)
        n0 = comm.allreduce(np.einsum('ij,ij->i', V_loc, W_loc))
        G = comm.allreduce(V_loc @ W_loc.T)                 # <v_i, R v_j>
        Q = self.phi_frechet[order, :m].astype(np.float64) if m else \
            np.zeros((0, n_own))
        C = comm.allreduce(Q @ W_loc.T) if m else np.zeros((0, nb))

        # ---- sequential acceptance on the Gram algebra (exact classical GS)
        # For the running residual r_k of candidate k:
        #   h_k[i] = <r_k, R v_i> = G[k,i] - C[:,k].C[:,i] - sum_j d_j[k] d_j[i]
        # with d_j = <q_j, R v_.> the projection row of accepted q_j. The
        # pivot h_k[k] is the residual S-norm squared, so the reference
        # predicate `n0 - sum spq^2 > eps*n0` reads h_k[k] > eps*n0[k].
        D = np.zeros((nb, nb))
        acc = []
        h_piv = []
        for k in range(nb):
            h = G[k] - (C[:, k] @ C if m else 0.0)
            if acc:
                Dacc = D[acc]                               # (ka, nb)
                h -= Dacc[:, k] @ Dacc
            nk = h[k]
            if nk > self.epsilon_gs * n0[k]:
                acc.append(k)
                D[k] = h / np.sqrt(nk)
                h_piv.append(nk)

        ka = len(acc)
        # ---- materialize the accepted residuals from the actual vectors
        Racc = V_loc[acc].copy()                             # (ka, n_own)
        if m:
            Racc -= (C[:, acc]).T @ Q
        for idx in range(ka):                               # triangular part
            for jdx in range(idx):
                Racc[idx] -= D[acc[jdx], acc[idx]] * Racc[jdx]
            Racc[idx] /= np.sqrt(h_piv[idx])

        # ---- CGS2: one immediate reorthogonalization, against Q, then
        # inside the block by Cholesky QR. G2 holds the overlaps of the rows
        # BEFORE this correction: subtracting them row after row against
        # already corrected rows only squares the in-block error, which then
        # grows from buffer to buffer (wrong bases for small epsilon_gs).
        if ka:
            W2 = self._r_matvec_owned(Racc, comm)             # (ka, n_own)
            C2 = comm.allreduce(Q @ W2.T) if m else np.zeros((0, ka))
            G2 = comm.allreduce(Racc @ W2.T)                # (ka, ka)
            if m:
                Racc -= C2.T @ Q
            # Gram matrix of the rows once projected: G2 - C2^T C2 = L L^T
            L2 = scipy.linalg.cholesky(G2 - C2.T @ C2, lower=True)
            Racc = scipy.linalg.solve_triangular(L2, Racc, lower=True)
            # re-normalize with the actual residual norms
            W3 = self._r_matvec_owned(Racc, comm)
            n3 = comm.allreduce(np.einsum('ij,ij->i', Racc, W3))
            Racc /= np.sqrt(n3)[:, None]

        # ---- store (float32-quantized rows, growth as the reference)
        for idx, j in enumerate(acc):
            if m >= self.size_phi:
                old_size = self.size_phi
                self.size_phi *= 2
                new_phi = np.zeros((self.n_tangents + 1, self.size_phi, n_own))
                new_phi[:, :old_size, :] = self.phi_frechet
                self.phi_frechet = new_phi

                new_snapshots = np.zeros((self.n_tangents + 1, self.size_phi))
                new_snapshots[:, :old_size] = self.snapshots_time
                self.snapshots_time = new_snapshots
            self.size_rom_frechet[order] = m + 1
            self.phi_frechet[order, m, :] = Racc[idx]
            self.snapshots_time[order, m] = self.buffer_time_index[order, j]
            m += 1

        # ---- optional dyadic capture cadence (disabled by default):
        # after a flush accepting < 5% of its candidates, double this
        # order's capture stride (up to 16x) -- late-window candidates
        # carry almost no new subspace content at long recording windows.
        if getattr(self, "dyadic_cadence", False) and nb >= 10 \
                and ka / nb < 0.05 and self.capture_mul[order] < 16:
            self.capture_mul[order] *= 2


    def modified_gram_schmidt_mpi(self, A, comm):
        """Final modified Gram-Schmidt over the collected snapshot set.

        A holds one row per collected snapshot on this rank's OWNED
        columns (local layout). For each accepted pivot, the R-product of
        the pivot is reconstructed on the full grid through the halo
        exchange (the pivot's global vector is fully determined by its
        owned values), all remaining-row projections are computed as one
        blocked GEMV and one allreduce, then applied as a blocked rank-1
        update in place on A (dtype preserved). The basis buffer grows
        geometrically (no per-row np.resize). phi is rebuilt only when at
        least one pivot is accepted, matching the reference's np.resize
        append semantics. At one rank the owned columns are all columns
        and the arithmetic is the plain full-width path, unchanged.
        """
        n_own = A.shape[1]
        nodes = self.subdomain.nodes_list
        nxg = self.subdomain.nx * self.subdomain.ny
        n = A.shape[0]
        blk = 256  # MGS-local block: fewer Python iterations over the tail

        # At one rank nodes_list spans the full local range: the pivot rows
        # are already the global vectors and the [:, nodes] gathers are
        # identities -- keep the full-width fast path bit-for-bit.
        full = (n_own == nxg) and bool(np.array_equal(nodes, np.arange(n_own)))

        size_rom = 0
        cap = max(self.phi.shape[0], blk)
        buf = np.zeros((cap, n_own), dtype=np.float32)
        v = np.zeros(n_own)
        # preallocated f64 projection buffer: no per-block allocation
        gbuf = np.empty((blk, n_own))

        for k in range(n):
            v[:] = A[k, :]
            if full:
                w = self.R.dot(v)
            else:
                # the pivot's ghost values are defined by the owners; one
                # halo exchange reconstructs the global vector exactly
                w = self._r_matvec_owned(v[None, :], comm)[0]
            n0 = comm.allreduce(np.dot(v, w))

            if n0 < self.epsilon_gs:
                continue

            r = np.sqrt(n0)
            q = v / r

            if size_rom >= cap:
                cap *= 2
                newbuf = np.zeros((cap, n_own), dtype=np.float32)
                newbuf[:size_rom] = buf[:size_rom]
                buf = newbuf
            buf[size_rom] = q  # stored as float32, as the reference did
            size_rom += 1

            w /= r
            tail = n - k - 1
            if tail > 0:
                sp = np.empty(tail)
                filled = 0
                while filled < tail:
                    i1 = min(filled + blk, tail)
                    Ab = A[k + 1 + filled: k + 1 + i1]
                    if full:
                        np.copyto(gbuf[: i1 - filled], Ab)
                        sp[filled:i1] = gbuf[: i1 - filled] @ w
                    else:
                        # A is already owned-columns-only: plain GEMV
                        sp[filled:i1] = Ab.astype(np.float64) @ w
                    filled = i1
                sp = comm.allreduce(sp)

                filled = 0
                while filled < tail:
                    i1 = min(filled + blk, tail)
                    Ab = A[k + 1 + filled: k + 1 + i1]  # view; dtype preserved
                    Ab -= sp[filled:i1, None] * q[None, :]
                    filled = i1

        if size_rom > 0:
            self.phi = buf[:size_rom].copy()



    def create_final_basis(self, comm):
        snapshots = np.concatenate([self.phi_frechet[f, :self.size_rom_frechet[f], :] for f in range(self.n_tangents+1)], axis=0)
        # phi_frechet is dead once the snapshots are extracted (the reduced
        # matrices are built from self.phi only). Release the large array
        # BEFORE the final-MGS peak instead of zero-filling it (the old
        # full-array write cost O(size_phi*nx) on dead data); a 1-row
        # placeholder keeps .shape[2] valid for any late GS access.
        # set_direction_frechet renews the full allocation for the next
        # shot/direction.
        nx = snapshots.shape[1]
        self.phi_frechet = np.zeros((self.n_tangents + 1, 1, nx), dtype=np.float32)

        snapshots_time = np.concatenate([self.snapshots_time[f, :self.size_rom_frechet[f]] for f in range(self.n_tangents+1)])
        self.snapshots_time = np.zeros((self.n_tangents + 1, 1), dtype=np.int64)
        ind = np.argsort(snapshots_time)
        snapshots = snapshots[ind,:]

        self.modified_gram_schmidt_mpi(snapshots, comm)

        if comm.Get_rank() == 0:
            print("\nNumber of ROM basis functions:", self.phi.shape[0])




    ROM_FILE = "reduced.npz"
    ROM_KEYS = ("M", "S", "Mp", "Sp", "Src", "Rcv")

    def write_reduced_matrices(self, comm):
        """Project the operators on the basis and write them for the line
        search: ONE file per shot, written by rank 0.

        Each rank projects on the basis columns it owns; the partial
        products are summed on rank 0 (Reduce), which writes
        phi/shot_<id>/reduced.npz through a temporary file and an atomic
        rename (a reader never sees a partial file). This replaces six HDF5
        files per rank and per shot (384 files per shot at 64 ranks), which
        every rank then re-read and allreduce-summed at every ROM probe.
        """
        rank = comm.Get_rank()
        nodes = self.subdomain.nodes_list
        phi = self.phi  # local layout: one column per owned node
        M = self.M[np.ix_(nodes,nodes)]
        S = self.S[np.ix_(nodes,nodes)]
        # An L=0 capture-only basis carries no perturbation direction, so
        # Mp/Sp may be absent: the reduced Taylor shift matrices are then
        # written as zero (the ROM cost curve is constant in alpha, which
        # is exactly what the L=0 diagnostic is meant to quantify).
        has_direction = getattr(self, "Mp", None) is not None
        part = {"M": phi @ M @ phi.T, "S": phi @ S @ phi.T}
        if has_direction and getattr(self, "n_directions", 1) > 1:
            part["Mp"] = np.stack([phi @ Mp[np.ix_(nodes,nodes)] @ phi.T for Mp in self.MpList])
            part["Sp"] = np.stack([phi @ Sp[np.ix_(nodes,nodes)] @ phi.T for Sp in self.SpList])
        elif has_direction:
            part["Mp"] = phi @ self.Mp[np.ix_(nodes,nodes)] @ phi.T
            part["Sp"] = phi @ self.Sp[np.ix_(nodes,nodes)] @ phi.T
        else:
            part["Mp"] = np.zeros_like(part["M"])
            part["Sp"] = np.zeros_like(part["S"])

        # The projected source and receiver rows must count each support
        # node exactly ONCE across ranks: each rank contributes the partial
        # sum over the support nodes it owns, and the Reduce below sums the
        # contributions -- each global node enters exactly once, via its
        # unique owner. Rank 0 thus holds the complete rows of every
        # receiver, whichever rank owns it in the full-order decomposition.
        nodes_arr = np.asarray(self.subdomain.nodes_list)
        order_idx = np.argsort(nodes_arr)
        sorted_nodes = nodes_arr[order_idx]

        def _owned_local(cols):
            """(local column indices, mask) of the owned support nodes."""
            pos = np.searchsorted(sorted_nodes, cols)
            pos_c = np.minimum(pos, nodes_arr.size - 1)
            ok = sorted_nodes[pos_c] == cols
            return order_idx[pos_c[ok]], ok

        for key, nodes_at, weights in (("Src", self.SrcNodes, self.SrcNodalWeights),
                                      ("Rcv", self.RcvNodes, self.RcvNodalWeights)):
            rows = np.zeros((nodes_at.shape[0], phi.shape[0]))
            for i in range(nodes_at.shape[0]):
                lcols, ok = _owned_local(nodes_at[i])
                rows[i, :] = phi[:, lcols] @ np.asarray(weights[i])[ok]
            part[key] = rows

        total = {}
        for key in self.ROM_KEYS:
            a = np.ascontiguousarray(part[key], dtype=np.float64)
            buf = np.empty_like(a) if rank == 0 else None
            comm.Reduce(a, buf, op=MPI.SUM, root=0)
            total[key] = buf

        if rank == 0:
            shot_dir = os.path.join(self.basis_directory, "shot_"+str(self.shot_id))
            os.makedirs(shot_dir, exist_ok=True)
            tmp = os.path.join(shot_dir, f".{self.ROM_FILE}.tmp")
            with open(tmp, "wb") as f:
                np.savez(f, **total)
            os.replace(tmp, os.path.join(shot_dir, self.ROM_FILE))
        comm.Barrier()  # the file exists on every rank before returning

    def _load_reduced(self, comm):
        """Reduced operators and projected rows of the current shot, on rank 0
        only, cached per shot and reloaded only when the file changes (a new
        basis): each basis is read once, not once per probe."""
        path = os.path.join(self.basis_directory, "shot_"+str(self.shot_id), self.ROM_FILE)
        cache = self.__dict__.setdefault("_rom_cache", {})
        st = os.stat(path)
        stamp = (path, st.st_mtime_ns, st.st_size)
        hit = cache.get(self.shot_id)
        if hit is None or hit[0] != stamp:
            with np.load(path) as z:
                cache[self.shot_id] = (stamp, {k: z[k] for k in self.ROM_KEYS})
        return cache[self.shot_id][1]

    def _reduced_operators_all_ranks(self, comm):
        """Reduced operators and projected rows of the current shot on every
        rank of ``comm``: loaded by rank 0 (cached per basis file) and
        broadcast once per new basis, then cached on every rank."""
        rank = comm.Get_rank()
        z = self._load_reduced(comm) if rank == 0 else None
        if rank == 0:
            hit = self.__dict__.get("_rom_cache", {}).get(self.shot_id)
            key = (self.shot_id, hit[0] if hit is not None else ("legacy", id(z)))
            shapes = {k: z[k].shape for k in self.ROM_KEYS}
        else:
            key = shapes = None
        key, shapes = comm.bcast((key, shapes), root=0)
        cache = self.__dict__.setdefault("_rom_all", {})
        if cache.get("key") != key:
            ops = {}
            for k in self.ROM_KEYS:
                buf = np.ascontiguousarray(z[k], dtype=np.float64) if rank == 0 else np.empty(shapes[k])
                comm.Bcast(buf, root=0)
                ops[k] = buf
            cache.clear()
            cache.update(key=key, ops=ops)
        return cache["ops"]

    def _rom_sub_comm(self, comm, p):
        """First p ranks of comm (cached); COMM_NULL on the others."""
        cache = self.__dict__.setdefault("_rom_sub", {})
        if cache.get("p") != p or cache.get("parent") is not comm:
            if cache.get("sub") not in (None, MPI.COMM_NULL):
                cache["sub"].Free()
            rank = comm.Get_rank()
            sub = comm.Split(0 if rank < p else MPI.UNDEFINED, rank)
            cache.update(p=p, parent=comm, sub=sub)
        return cache["sub"]

    def run_reduced_forward(self, comm):
        """Whole reduced forward of the current shot (replaces the per-step
        execute path in ROM mode).

        The rows of the reduced state are distributed over the first p ranks
        of ``comm``, with p such that each rank's slice of the propagator
        (2 N^2 / p doubles) is about rom_slice_kb (default 256 kB, i.e.
        held in the core's L2 cache): fewer ranks for a small basis, where the
        per-step Allgatherv latency dominates (e.g. Marmousi model on 64 ranks: N=266
        -> p=5, 1.3 s per evaluation; N=1027 -> p=64, 2.5 s, against 3.3 and
        49 s on rank 0 alone). rom_ranks forces p. The receiver traces are summed on rank 0 into PAtRecvs and
        broadcast by get_pressure_at_receivers, as in the serial path."""
        ops = self._reduced_operators_all_ranks(comm)
        N = ops["M"].shape[0]
        size, rank = comm.Get_size(), comm.Get_rank()
        p = int(self.rom_ranks)
        if p <= 0:
            slice_bytes = 1024 * float(self.rom_slice_kb)
            p = int(np.ceil(2.0 * N * N * 8 / slice_bytes))
        p = max(1, min(size, N, p))
        sub = self._rom_sub_comm(comm, p)
        if sub != MPI.COMM_NULL:
            partial = np.zeros_like(self.PAtRecvs)
            counts = [N // p + (1 if i < N % p else 0) for i in range(p)]
            displs = [int(v) for v in np.concatenate(([0], np.cumsum(counts)[:-1]))]
            r0, r1 = displs[rank], displs[rank] + counts[rank]
            M = shifted_reduced(ops["M"], ops["Mp"], self.alpha)
            S = shifted_reduced(ops["S"], ops["Sp"], self.alpha)
            A, B = reduced_row_operators(M, S, ops["Src"], self.dt, r0, r1)
            Rloc = np.ascontiguousarray(ops["Rcv"][:, r0:r1])
            samples = receiver_samples(self.min_time_sim, self.max_time, self.dt, self.dt_seismo)
            source = np.asarray(self.source_value, dtype=np.float64).reshape(len(self.source_value), -1)
            partial[:] = reduced_forward_loop(A, B, Rloc, source, samples,
                                            self.PAtRecvs.shape[0], counts, displs, sub)
            # global rank 0 is rank 0 of sub; the other ranks hold no rows
            sub.Reduce(partial, self.PAtRecvs if rank == 0 else None, op=MPI.SUM, root=0)
