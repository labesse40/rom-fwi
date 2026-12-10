import os

import numpy as np
import h5py
from scipy.fftpack import fftfreq, ifft, fft
import scipy.sparse
from scipy.sparse.linalg import factorized

from ..sem.mesh import Domain, Subdomain
from ..sem.partition import MpiDecomposition
from .snapshots import SnapshotStore
from mpi4py import MPI

from ..sem.kernels import build_mass_acoustic_sem, build_stiffness_acoustic_sem, build_local_mass_term_sem, \
                       build_damping_sem, lagrange_nodal_weights, compute_gradient, \
                       csr_matvec, csc_matvec



def diagonal_or_none(A):
    """Diagonal of the sparse matrix A if A is exactly diagonal, else None.

    The SEM mass matrices are diagonal by construction (GLL quadrature on the
    interpolation nodes), so their matvec is a scaling; the check keeps the
    sparse product for any operator that is not."""
    d = A.diagonal()
    off = A - scipy.sparse.diags(d, format=A.format if A.format in ("csr", "csc") else "csr")
    off.eliminate_zeros()
    return np.ascontiguousarray(d) if off.nnz == 0 else None

class AcousticSolver2D:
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
                 solver_name="SEM2D",
                 solver_type="modelling",
                 L=None,
                 Nxy=None,
                 K=None,
                 bound="neumann",
                 freesurface=False,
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
            **kwargs : dict
                Additional keyword arguments
                Default is None
        """
        assert isinstance(dt, (float, type(None))), "dt must be a float or None"
        assert isinstance(min_time, (float, type(None))), "min_time must be a float or None"
        assert isinstance(max_time, (float, type(None))), "max_time must be a float or None"
        assert isinstance(dt_seismo, (float, type(None))), "dt_seismo must be a float or None"
        assert isinstance(dt_wavefield, (float, type(None))), "dt_wavefield must be a float or None"
        assert isinstance(source_type, (str, type(None))), "source_type must be a string or None"
        assert isinstance(source_freq, (float, type(None))), "source_freq must be a float or None"
        assert isinstance(solver_type, str), "solver_type must be a string"
        assert isinstance(L, (list, float, type(None))), "L must be a list, float, or None"
        assert isinstance(Nxy, (list, int, type(None))), "Nxy must be a list, int, or None"
        assert isinstance(K, (int, type(None))), "K must be an int or None"
        assert isinstance(bound, str), "bound must be a string"
        assert isinstance(freesurface, bool), "freesurface must be a boolean"

        if dt is not None:
            assert dt > 0, "dt must be bigger than 0"
        self.dt = dt
        self.min_time = min_time
        self.min_time_sim = min_time
        self.max_time = max_time
        self.max_time_sim = max_time
        # dt_seismo must be a multiple of dt
        if dt_seismo is not None and dt is not None:
            if dt_seismo > dt:
                ratio = dt_seismo / dt
                if not ratio.is_integer():
                    if ratio > 1:
                        dt_seismo = round(ratio) * dt
                    else:
                        dt_seismo = dt
            elif dt_seismo < dt:
                dt_seismo = dt
        self.dt_seismo = dt_seismo
        # dt_wavefield must be bigger or equal to dt_seismo and also a multiple of dt_seismo
        if dt_wavefield is not None and dt_seismo is not None:
            if dt_wavefield > dt_seismo:
                ratio = dt_wavefield / dt_seismo
                if not ratio.is_integer():
                    if ratio > 1:
                        dt_wavefield = round(ratio) * dt_seismo
                    else:
                        dt_wavefield = dt_seismo
            elif dt_wavefield < dt_seismo:
                dt_wavefield = dt_seismo
        self.dt_wavefield = dt_wavefield
        self.source_type = source_type
        self.source_freq = source_freq
        assert solver_type.lower() in ("modelling", "modeling", "inversion", "fwi"), \
            "solver_type takes the values: 'modelling', 'modeling', 'inversion', or 'fwi'."
        self.solver_type = solver_type
        self.solver_name = solver_name
        self.L = L
        self.Nxy = Nxy
        self.K = K
        self.bound = bound
        self.freesurface = freesurface
        self.first_init = True
        self.is_init = False
        self.min_time_sim = min_time
        self.max_time_sim = max_time
        self.args = kwargs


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


    def initialize(self, rank=0, comm=None, vel=None):
        """
        Initializes the 2D Spectral Element Method (SEM) solver.

        This method sets up the computational domain, MPI decomposition, and subdomain
        for the solver. It also applies the initial conditions to the system.

        rank : int, optional
            The process rank in a parallel computation. Default is 0.
        comm : MPI communicator, optional
            The MPI communicator object for parallel execution. Default is None.
        vel : ndarray, optional
            The velocity model used for the simulation. Default is None.

        Attributes Set
        ---------------
        is_init : bool
            A flag indicating whether the solver has been initialized.
        first_init : bool
            A flag used to track the initialization state during the setup process.
        subdomain : Subdomain
            The subdomain object representing the local computational domain.
        mpi : MpiDecomposition
            The MPI decomposition object for parallel processing.

        Example
        -------
        >>> solver = AcousticSolver2D()
        >>> solver.initialize(rank=0, comm=MPI.COMM_WORLD, vel=velocity_model)

        """

        if rank==0:
            print("Initializing solver")

        if not self.first_init:
            raise RuntimeError("Solver can only be initialized once. Reinitialize instead.")

        if self.dt is None:
            raise ValueError("dt must be set before initializing the solver")

        if self.dt_seismo is None:
            self.dt_seismo = self.dt

        if self.dt_wavefield is None:
            self.dt_wavefield = self.dt_seismo

        if isinstance(self.L, list) and all(isinstance(i, float) for i in self.L):
            Lx = self.L[0]
            if len(self.L) > 1:
                Ly = self.L[1]
            else:
                Ly = self.L[0]
        else:
            Lx = self.L
            Ly = self.L

        if isinstance(self.Nxy, list) and all(isinstance(i,int) for i in self.Nxy):
            Ix = self.Nxy[0]
            if len(self.Nxy) > 1:
                Iy = self.Nxy[1]
            else:
                Iy = self.Nxy[0]
        else:
            Ix = self.Nxy
            Iy = self.Nxy

        if isinstance(self.K,int):
            K = self.K
        else:
            raise ValueError("K must be an int")

        domain = Domain(Lx=Lx,Ix=Ix,Ly=Ly,Iy=Iy,K=K,boundary_conditions=self.bound,freesurface=self.freesurface)
        self.mpi = MpiDecomposition(comm)
        self.subdomain = Subdomain(domain,self.mpi)

        self.velocity = vel[self.subdomain.glob_elems] if vel is not None else None

        self.is_init = True
        self.precompute_sem_matrices(comm)
        # Set taper
        use_taper = self.args.get("use_taper", False) # Must be set to True to activate taper
        in_upper = self.args.get("in_upper", False)
        export_taper = self.args.get("export_taper", False)
        sponge_width = self.args.get("sponge_width", 0.1)
        sponge_factor = self.args.get("sponge_factor", 1.0)
        # Array containing taper values. Only allocate when the sponge
        # taper is actually enabled: the per-step application is disabled
        # (see execute()) and init_sponge_taper is the sole writer, so an
        # unused full-grid float64 array is pure waste otherwise.
        if use_taper:
            self.Taper = np.ones((self.subdomain.nx*self.subdomain.ny), dtype=np.float64)
        else:
            self.Taper = None
        # Compute sponge values (if needed)
        if use_taper:
            self.init_sponge_taper(sponge_width=sponge_width, sponge_factor=sponge_factor, in_upper=in_upper, v_max=max(vel), export_taper=export_taper, comm=comm)

        # Initialize the source term vector
        self.F = np.zeros((self.subdomain.nx*self.subdomain.ny), dtype=np.float64)
        # Initialize source values
        self.getsrcvalues()


    def init_fields(self,nxyr=1):
        """
        Initializes the fields required for the 2D acoustic solver.

        This method sets up the arrays used during a shot simulation: the P-wave seismogram,
        P wavefields, adjoint wavefield, and gradient.

        Args:
            nxyr (int): The number of receiver points (per shot) in the simulation.

        Attributes:
            PAtRecvs (numpy.ndarray): A 2D array of shape (Nt, nxyr) to store the
                P-wave seismogram at receiver locations, where Nt is the number of
                time steps.
            Pn1 (numpy.ndarray): A 2D array of shape (subdomain.nx * subdomain.ny, Nt)
                to store the P-wave wavefield at time t+1.
            Padj (numpy.ndarray): A 2D array of shape (subdomain.nx * subdomain.ny, Nt)
                to store the adjoint wavefield. Only initialized if the simulation
                type is "inversion" or "fwi".
            grad (numpy.ndarray): A 1D array of shape (subdomain.nx * subdomain.ny)
                to store the gradient. Only initialized if the simulation type is
                "inversion" or "fwi".
        """

        if self.dt_seismo != self.dt:
            Nt = (self.max_time - self.min_time) / self.dt_seismo
        else:
            Nt = (self.max_time - self.min_time) / self.dt
        Nt = int(round(Nt)) + 1

        # P-wave Seismogram
        self.PAtRecvs = np.zeros((Nt,nxyr),dtype=np.float64)
        # P-wave Wavefield at t-1, t, and t+1, stored in float32 (half the
        # memory traffic of the time loop).
        n = self.subdomain.nx*self.subdomain.ny
        self.Pn0 = np.zeros(n, dtype=np.float32)
        self.Pn1 = np.zeros(n, dtype=np.float32)
        self.Pn2 = np.zeros(n, dtype=np.float32)
        # float64 mirrors of the three wavefields, rotated together with them by
        # update_past_wavefield and refreshed by execute(). The operators are
        # float64, so every sparse matvec of the time loop would otherwise
        # allocate a float64 upcast of the float32 field (two per step); with
        # the mirrors the upcast happens once per step, into a buffer, and the
        # matvec kernels read the f64 array directly. The upcast is exact, so
        # the time loop is bit-identical.
        self._cP0 = np.zeros(n, dtype=np.float64)
        self._cP1 = np.zeros(n, dtype=np.float64)
        self._cP2 = np.zeros(n, dtype=np.float64)
        # Reusable buffers of the time step: the fused mass-matvec combination
        # (2*Pn1 - Pn0), the right-hand side, and the two matvec outputs.
        self._Ptmp = np.zeros(n, dtype=np.float64)
        self._rhs = np.zeros(n, dtype=np.float64)
        self._Tk = np.zeros(n, dtype=np.float64)
        self._Td = np.zeros(n, dtype=np.float64)

        if self.solver_type.lower() == "inversion" or self.solver_type.lower() == "fwi":
            # Adjoint wavefield
            self.Padj = np.zeros(n, dtype=np.float32)
            # Gradient
            self.grad = np.zeros((self.subdomain.Ix*self.subdomain.Iy), dtype=np.float64)


    def reinit_solver(self, comm=None):
        """
        Reinitialize the 2D SEM acoustic solver.

        This method resets the solver's initialization state and recalculates
        the mass, stiffness, and damping matrices for the subdomain based on
        the velocity model. It prepares the solver for subsequent computations.

        Steps:
        -------
        1. Extract the velocity model for the subdomain using global element indices.
        2. Reshape the velocity model to match the subdomain's grid dimensions.
        3. Compute the mass and stiffness matrices using the Spectral Element Method (SEM).
        4. Compute the damping matrix using the SEM.
        5. Calculate the modified mass matrices (MpS and MmS) incorporating damping.

        Notes:
        ------
        - `subdomain` contains information about the local subdomain, including
          global element indices (`glob_elems`) and grid dimensions (`Ix`, `Iy`).
        - `dt` is the time step used in the solver.
        - This method should be called when the solver needs to be reinitialized
          after changes to the velocity model or other parameters.

        Attributes:
        -----------
        - self.first_init (bool): A flag indicating if it is the first initialization
          of the solver. Set to False to indicate reinitialization.
        """
        if self.is_init:
            self.precompute_sem_matrices(comm)
        else:
            raise RuntimeError("Solver must be initialized before reinitialization.")

        if self.first_init:
            self.first_init = False


    def precompute_sem_matrices(self, comm=None):
        """
        Compute SEM matrices right after (re)initialization.
        This method sets up the initial matrices for the solver by:
        - Retrieving the velocity model for the current subdomain.
        - Reshaping the velocity model to match the subdomain's grid dimensions.
        - Building the mass and stiffness matrices using the SEM (Spectral Element Method).
        - Constructing the damping matrix using the SEM.
        - Calculating the modified mass matrices (MpS and MmS) by incorporating the damping effects.
        Note:
            This function assumes that the solver's state is not yet initialized.
        """

        if self.is_init:

            model = self.velocity.reshape((self.subdomain.Iy,self.subdomain.Ix)).T

            self.S = build_damping_sem(self.subdomain, 1/model)
            self.M = build_mass_acoustic_sem(self.subdomain, 1/(model**2))
            self.Mdiag = diagonal_or_none(self.M)
            self._bind_operator_arrays()

        else:
            print("Bad call to precompute_sem_matrices? Initialize solver first")
            pass

        # Pre-factorize for faster time step computations
        A = self.M + 0.5 * self.dt * self.S
        
        self.solve = factorized(A)
        del A
        # Calculate mass matrix without model, the mass matrix term used when computing the gradient.
        # Also calculate stiffness matrix. In the acoustic case it does not depend on the model.
        if self.first_init:

            self.R = build_stiffness_acoustic_sem(self.subdomain)
            self._bind_operator_arrays()

            if self.solver_type.lower() == "inversion" or self.solver_type.lower() == "fwi":
                self.Mterm = build_local_mass_term_sem(self.subdomain)


    def _bind_operator_arrays(self):
        """Expose the CSR arrays of R and the CSC arrays of S for the numba
        matvec kernels of the time step (sem.kernels.csr_matvec / csc_matvec).

        The kernels take the three raw arrays rather than the sparse matrix so
        they can write into a preallocated output; rebinding is a handful of
        attribute reads and is re-done whenever S or R is rebuilt.
        """
        S = self.S
        self._S_indptr = np.ascontiguousarray(S.indptr)
        self._S_indices = np.ascontiguousarray(S.indices)
        self._S_data = np.ascontiguousarray(S.data)
        M = getattr(self, "M", None)
        if M is not None:
            # M is assembled CSC; its matvec kernel reproduces scipy's
            # csc_matvec accumulation order, so routing it through the kernel
            # only removes the per-call output allocation.
            self._M_indptr = np.ascontiguousarray(M.indptr)
            self._M_indices = np.ascontiguousarray(M.indices)
            self._M_data = np.ascontiguousarray(M.data)
        R = getattr(self, "R", None)
        if R is not None:
            self._R_indptr = np.ascontiguousarray(R.indptr)
            self._R_indices = np.ascontiguousarray(R.indices)
            self._R_data = np.ascontiguousarray(R.data)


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
        if "forward" in dirflag.lower():
            timesample -= int(np.round(self.min_time_sim/self.dt)) # Make sure timesample starts at 0
            self.update_forward_source_term(self.source_value[timesample,:])
        elif "backward" in dirflag.lower():
            self.update_backward_source_term(self.source_value[timesample,:])
        else:
            raise ValueError("dirflag must be 'forward' or 'backward'")

        self.update_past_wavefield()

        # Expanded form: applying the matrices to vectors directly avoids
        # building the sparse combinations (2M - dt^2 R) and (M - dt/2 S)
        # at every time step (each is a sparse-sparse addition with O(nnz)
        # work plus allocation). Same terms, matvec order.
        #
        # Every term is written into a preallocated buffer, and the sparse
        # products go through the numba kernels of sem.kernels, which read the
        # float64 mirrors of the wavefields and write into `out`. The previous
        # form allocated a fresh float64 array per term and per matvec -- nine
        # per time step, two of them a float64 upcast of a float32 field. The
        # kernels reproduce scipy's accumulation order, so the step stays
        # bit-identical to M*(2*Pn1-Pn0) - dt2*(R@Pn1) + 0.5*dt*(S@Pn0) + dt2*F.
        dt2 = self.dt**2
        # Fused mass-matvec: M @ (2*Pn1 - Pn0) replaces
        # 2*(M @ Pn1) - (M @ Pn0): one sparse matvec fewer per step.
        np.multiply(self._cP1, 2.0, out=self._Ptmp)
        self._Ptmp -= self._cP0
        rhs = self._rhs
        if self.Mdiag is not None:
            np.multiply(self.Mdiag, self._Ptmp, out=rhs)
        else:
            csc_matvec(self._M_indptr, self._M_indices, self._M_data, self._Ptmp, rhs)
        csr_matvec(self._R_indptr, self._R_indices, self._R_data, self._cP1, self._Tk)
        self._Tk *= dt2
        rhs -= self._Tk
        csc_matvec(self._S_indptr, self._S_indices, self._S_data, self._cP0, self._Td)
        self._Td *= 0.5 * self.dt
        rhs += self._Td
        # dt2*F into the buffer the stiffness term has already released.
        np.multiply(self.F, dt2, out=self._Tk)
        rhs += self._Tk
        self.Pn2[:] = self.solve(rhs)
        if self.freesurface:
            # Apply free surface condition if needed
            self.Pn2[self.subdomain.upper_nodes] = 0.0
        # Apply taper to the wavefield
        #self.Pn2[:] *= self.Taper[:]
        # synchronize() updates the ghost nodes of the array it is handed in
        # place and returns that same array, so no copy back is needed.
        self.mpi.synchronize(self.Pn2, self.subdomain)
        # Refresh the float64 mirror the next step's matvecs read.
        np.copyto(self._cP2, self.Pn2)


    def finalize(self):
        """
        Finalize simulation. Sets the solver to None and cleans up the memory.
        This should be called at the end of the simulation.
        """
        if self.is_init:
            print("Finalizing solver")
            self.solver_type = None
            self.first_init = True
            self.is_init = False

            # Reset source values and frequencies
            self.source_value = None
            self.source_freq = None
            self.source_type = None
            self.dt = None
            self.min_time = None
            self.max_time = None
            self.dt_seismo = None
            self.dt_wavefield = None

            print("Solver finalized and resources cleaned up.")


    def output_vtk(self, time):
        """
        Output VTK with wavefields stored during propagation.

        Parameters
        ----------
            time : float
                Current time of simulation
        """
        # TODO
        pass


    def getsrcvalues(self):
        """
        Evaluate source used in the simulation.
        Only Ricker wavelets of order {0 - 4} are accepted for the moment.

        ricker0 corresponds to the standard Gaussian wavelet.
        ricker{1-4} corresponds to the {1-4}-order derivatives of the Gaussian wavelet.
        """
        source_types = ("ricker0", "ricker1", "ricker2", "ricker3", "ricker4")
        assert self.source_type in source_types, f"Only {source_types} are allowed"

        f0 = self.source_freq
        self.maxfreq = 2.5*f0
        #delay = 1.0 / f0 # Not efficient
        delay = 1.2 / f0 # Ricker "golden rule" as usually defined (best for safeguard)
        #delay = 2.0*np.sqrt(np.pi) / (3*f0) # Close to the value of the "golden rule", assumes a cut frequency of 3*f0
        alpha = - ( f0 * np.pi )**2

        nsamples = int( round( ( self.max_time - self.min_time ) / self.dt )) + 1
        source_value = np.zeros(( nsamples, 1 ))

        order = int( self.source_type[-1] )
        sgn = ( -1 )**( order + 1 )

        time = self.min_time
        for nt in range(nsamples):

            if self.min_time <= - delay:
                # Where does this empirical value comes from?
                # Maybe it should be 2x the delay?
                tmin = - 2.9 / f0
                tmax = 2.9 / f0
                time_d = time

            else:
                time_d = time - delay
                tmin = 0.0
                tmax = 2.9 / f0

            if (time > tmin and time < tmax) or ( self.min_time < - delay and time == tmin ):
                gaussian = np.exp( alpha * time_d**2)

                if order == 0:
                    source_value[nt, 0] = sgn * gaussian

                elif order == 1:
                    source_value[nt, 0] = sgn * ( 2 * alpha * time_d ) * gaussian

                elif order == 2:
                    source_value[nt, 0] = sgn * ( 2 * alpha + 4 * alpha**2 * time_d**2 ) * gaussian

                elif order == 3:
                    source_value[nt, 0] = sgn * ( 12 * alpha**2 * time_d + 8 * alpha**3 * time_d**3 ) * gaussian

                elif order == 4:
                    source_value[nt, 0] = sgn * ( 12 * alpha**2  + 48 * alpha**3 * time_d**2 + 16 * alpha**4 * time_d**4 ) * gaussian

            time += self.dt

        self.update_source_frequency(self.source_freq)
        self.update_source_value(source_value)
        #self.update_source_value(source_value/max(abs(source_value))) # Normalize the source value


    def update_source_value(self, value):
        """
        Update the source values in the simulation.

        Also sets the source term vector F to zero.

        Parameters
        ----------
            value : array/list
                List/array containing the value of the source for each time step
        """

        assert isinstance(value, (list, np.ndarray)), "value must be a list or numpy array"

        self.source_value = np.copy(value) if isinstance(value, np.ndarray) else value

        self.F[:] = 0


    def update_source_frequency(self, freq):
        """
        Overwrite source frequency

        Parameters
        ----------
            freq : float
                Frequency of the source in Hz
        """

        self.source_freq = freq


    def filter_source(self, fmax):
        """
        Filter the source function. Note that this will modify the starting time of the forward simulation to avoid discontinuity.

        Parameters
        -----------
            fmax : float/string
                Cut-off frequency (Hz). Frequencies above this value are attenuated.
                After filtering, the frequency band of the new source will be contained in the interval [0,fmax+1].
        """
        if str(fmax) == "all":
            return

        assert isinstance(fmax, (float, int)), "fmax must be a float or int"

        pad = int(round(self.source_value.shape[0]/2))
        n = self.source_value.shape[0] + 2 * pad

        tf = fftfreq(n, self.dt)
        y_fft = np.zeros((n,self.source_value.shape[1]), dtype=np.complex128)
        y = np.zeros(y_fft.shape, dtype=np.complex128)

        for i in range(y_fft.shape[1]):
            y_fft[pad:n-pad,i] = self.source_value[:,i]
            y_fft[:,i] = fft(y_fft[:,i])

        isup = np.where(tf>=fmax)[0]
        imax = np.where(tf[isup]>=fmax+1)[0][0]
        i1 = isup[0]
        i2 = isup[imax]

        iinf = np.where(tf<=-fmax)[0]
        imin = np.where(tf[iinf]<=-fmax-1)[0][-1]

        i3 = iinf[imin]
        i4 = iinf[-1]

        for i in range(y_fft.shape[1]):
            y_fft[i1:i2,i] = np.cos((isup[0:imax] - i1)/(i2-i1) * np.pi/2)**2 * y_fft[i1:i2,i]
            y_fft[i3:i4,i] = np.cos((iinf[imin:-1] - i4)/(i3-i4) * np.pi/2)**2 * y_fft[i3:i4,i]
            y_fft[i2:i3,i] = 0

        for i in range(y.shape[1]):
            y[:,i] = ifft(y_fft[:,i])

        it0 = int(round(abs(self.min_time/self.dt))) + pad

        d = int(round(1.2/fmax/self.dt)) # Using fmax instead of f0

        i1 = max(it0 - 4*d, 0)
        i2 = int(round(i1 + d/4))

        i4 = min(n,n - pad + 4*d)
        i3 = int(round(i4 - d/4))

        for i in range(y.shape[1]):
            y[i1:i2,i] = np.cos((np.arange(i1,i2) - i2)/(i2-i1) * np.pi/2)**2 * y[i1:i2,i]
            y[i3:i4,i] = np.cos((np.arange(i3,i4) - i3)/(i4-i3) * np.pi/2)**2 * y[i3:i4,i]
            y[max(i1-d,0):i1,i] = 0.0
            y[i4:min(i4+d,n),i] = 0.0

        t = np.arange(self.min_time-pad*self.dt, self.max_time+pad*self.dt+self.dt/2, self.dt)

        # Update the source values and the time minimum time of the simulation
        self.update_source_value(np.real(y[max(i1-d,0):min(i4+d,n),:]))
        self.min_time_sim = t[max(i1-d,0)]
        self.maxfreq = fmax

    def update_parameters(self,
                         dt=None,
                         min_time=None,
                         max_time=None,
                         dt_seismo=None,
                         dt_wavefield=None,
                         source_type=None,
                         source_freq=None,
                         solver_type="modelling",
                         L=None,
                         Nxy=None,
                         K=None,
                         bound=None,
                         freesurface=False,
                         **kwargs):
        """
        Update the parameters of the solver.
        This method allows modifying the parameters of the solver after initialization.
        It is useful to update the parameters without reinitializing the solver.

        If the velocity model is changed, the solver should be reinitialized.
        """
        assert isinstance(dt, (float, type(None))), "dt must be a float or None"
        assert isinstance(min_time, (float, type(None))), "min_time must be a float or None"
        assert isinstance(max_time, (float, type(None))), "max_time must be a float or None"
        assert isinstance(dt_seismo, (float, type(None))), "dt_seismo must be a float or None"
        assert isinstance(dt_wavefield, (float, type(None))), "dt_wavefield must be a float or None"
        assert isinstance(source_type, (str, type(None))), "source_type must be a string or None"
        assert isinstance(source_freq, (float, type(None))), "source_freq must be a float or None"
        assert isinstance(L, (list, float, type(None))), "L must be a list, float, or None"
        assert isinstance(Nxy, (list, int, type(None))), "Nxy must be a list, int, or None"
        assert isinstance(K, (int, type(None))), "K must be an int or None"
        assert isinstance(bound, str), "bound must be a string"
        assert isinstance(freesurface, bool), "freesurface must be a boolean"
        assert isinstance(min_time, float), "min_time must be a float"
        assert isinstance(max_time, float), "max_time must be a float"
        assert solver_type.lower() in ("modelling", "modeling", "inversion", "fwi"), \
            "solver_type takes the values: 'modelling', 'modeling', 'inversion', or 'fwi'."
        if dt is not None:
            assert dt > 0, "dt must be bigger than 0"
            self.dt = dt
        if min_time is not None:
            self.min_time = min_time
            self.min_time_sim = min_time
        if max_time is not None:
            self.max_time = max_time
            self.max_time_sim = max_time
        if dt_seismo is not None:
            # dt_seismo must be a multiple of dt
            if dt is not None:
                if dt_seismo > dt:
                    ratio = dt_seismo / dt
                    if not ratio.is_integer():
                        if ratio > 1:
                            dt_seismo = round(ratio) * dt
                        else:
                            dt_seismo = dt
                elif dt_seismo < dt:
                    dt_seismo = dt
            self.dt_seismo = dt_seismo
        if dt_wavefield is not None:
            # dt_wavefield must be bigger or equal to dt_seismo and also a multiple of dt_seismo
            if dt_seismo is not None:
                if dt_wavefield > dt_seismo:
                    ratio = dt_wavefield / dt_seismo
                    if not ratio.is_integer():
                        if ratio > 1:
                            dt_wavefield = round(ratio) * dt_seismo
                        else:
                            dt_wavefield = dt_seismo
                elif dt_wavefield < dt_seismo:
                    dt_wavefield = dt_seismo
            self.dt_wavefield = dt_wavefield
        if source_type is not None:
            self.source_type = source_type
        if source_freq is not None:
            self.source_freq = source_freq
        if L is not None:
            self.L = L
        if Nxy is not None:
            self.Nxy = Nxy
        if K is not None:
            self.K = K
        if bound is not None:
            self.bound = bound
        if freesurface is not None:
            self.freesurface = freesurface
        self.solver_type = solver_type
        self.args = kwargs


    def compute_src_and_rcv_constants(self, sources_coords=[], receivers_coords=[], comm=None):

        # If lists are empty source and receivers constants are not updated.
        self.precompute_rcv(receivers_coords)
        self.precompute_src(sources_coords)


    def precompute_rcv(self, rcv_coords=[]):

        # If input is a numpy array, convert to list for uniformity
        if isinstance(rcv_coords, np.ndarray):
            rcv_coords = rcv_coords.tolist()
        # If input is a single pair (list or tuple of two scalars), wrap it
        if (
            isinstance(rcv_coords, (list, tuple))
            and len(rcv_coords) == 2
            and all(isinstance(x, (int, float, np.integer, np.floating)) for x in rcv_coords)
        ):
            rcv_coords = [rcv_coords]

        self.RcvNodes = np.zeros((len(rcv_coords),(self.subdomain.K+1)**2), dtype=np.int64)
        self.RcvNodalWeights = np.zeros((len(rcv_coords),(self.subdomain.K+1)**2), dtype=np.float64)
        for receiver_index, (xr, yr) in enumerate(rcv_coords):

            ixr = xr % self.subdomain.h
            ixr /= self.subdomain.h
            iyr = yr % self.subdomain.h
            iyr /= self.subdomain.h

            nodes = self.subdomain.get_nodes_from_pos(xr, yr)
            if len(nodes) != 0:
                self.RcvNodes[receiver_index,:] = nodes
                self.RcvNodalWeights[receiver_index,:] = lagrange_nodal_weights(self.K,ixr,iyr)
            else:
                continue


    def precompute_src(self, src_coords):

        # If input is a numpy array, convert to list for uniformity
        if isinstance(src_coords, np.ndarray):
            src_coords = src_coords.tolist()
        # If input is a single pair (list or tuple of two scalars), wrap it
        if (
            isinstance(src_coords, (list, tuple))
            and len(src_coords) == 2
            and all(isinstance(x, (int, float, np.integer, np.floating)) for x in src_coords)
        ):
            src_coords = [src_coords]

        self.SrcNodes = np.zeros((len(src_coords),(self.subdomain.K+1)**2), dtype=np.int64)
        self.SrcNodalWeights = np.zeros((len(src_coords),(self.subdomain.K+1)**2), dtype=np.float64)
        for source_index, (xs, ys) in enumerate(src_coords):

            # Map the coordinates to the relative element coordinates inside [0,1]
            ixs = xs % self.subdomain.h
            ixs /= self.subdomain.h
            iys = ys % self.subdomain.h
            iys /= self.subdomain.h

            nodes = self.subdomain.get_nodes_from_pos(xs,ys)
            if len(nodes) != 0:
                self.SrcNodes[source_index,:] = nodes
                self.SrcNodalWeights[source_index,:] = lagrange_nodal_weights(self.K,ixs,iys)
            else:
                continue


    def update_forward_source_term(self, sourceval):
        """
        Constructs the source term vector by projecting the actual source value(s)
        onto the computational domain using Lagrange basis functions.

        Args:
            sourceval (float or nump.ndarray): The value(s) of the source to be applied at the nodes
            associated with the source position(s).

        """
        sourceval = np.asarray(sourceval)
        # First set the source term vector `F` to zero for all nodes associated with the source positions.
        for source_index in range(len(self.SrcNodes)):
            if self.SrcNodes[source_index] is not None:
                self.F[self.SrcNodes[source_index]] = 0.0
        for source_index in range(len(self.SrcNodes)):
            if self.SrcNodes[source_index] is not None:
                # Addition to account for nodes receiving the contribution of two sources (source offset <= node offset).
                self.F[self.SrcNodes[source_index]] += sourceval[source_index] * self.SrcNodalWeights[source_index]


    def update_backward_source_term(self, sourceval):
        """
        Computes the source term vector `F` for the adjoint modeling of a FWI process.
        Evidently, it can also be used in a RTM process.

        It calculates the source term vector `F` based on the reference source value(s) (`sourceval`),
        to be applied, at a given time, into the nodes associated with the receiver positions.

        Args:
            sourceval (float or nump.ndarray): The reference source value(s) of each seismic trace.
        """
        sourceval = np.asarray(sourceval)
        # First set the source term vector `F` to zero for all nodes associated with the source positions.
        for source_index in range(len(self.RcvNodes)):
            if self.RcvNodes[source_index] is not None:
                self.F[self.RcvNodes[source_index]] = 0.0
        for source_index in range(len(self.RcvNodes)):
            if self.RcvNodes[source_index] is not None:
                # Addition to account for nodes contributing to two receiver positions (receiver offset <= node offset).
                self.F[self.RcvNodes[source_index]] += sourceval[source_index] * self.RcvNodalWeights[source_index]


    def reset_pressure_at_receivers(self, nxyr=1):
        """
        Resets the pressure values at receiver locations.

        This method reinitializes the array used to store the P-wave seismogram
        at receiver locations. Values are set to zero.

        Parameters:
        -----------
        nxyr : int, optional
            The number of receiver points (per shot) in the simulation. Default is 1.
        """

        Nt = (self.max_time - self.min_time) / self.dt_seismo

        Nt = int(round(Nt)) + 1

        # Reset P-wave Seismogram
        self.PAtRecvs = np.zeros((Nt, nxyr), dtype=np.float64)


    def reset_wavefields(self, resetall=False):
        """
        Resets the wavefields used in the simulation.

        This method reinitializes the arrays representing the wavefields at
        different time steps (Pn0, Pn1, Pn2) to zero. If `resetall` is True,
        it also resets the adjoint wavefield (Padj) and the gradient (grad) to zero.
        """

        self.Pn0[:] = 0.0
        self.Pn1[:] = 0.0
        self.Pn2[:] = 0.0
        # The float64 mirrors must be cleared with the wavefields they mirror:
        # update_past_wavefield only rotates the triples.
        self._cP0[:] = 0.0
        self._cP1[:] = 0.0
        self._cP2[:] = 0.0

        # The source term F is NOT owned by update_forward_source_term: that
        # method zeroes only the CURRENT shot's SrcNodes before injecting,
        # so after a shot F keeps the last injected residual of that shot's
        # source on its (never-cleaned) support nodes. The next shot then
        # co-injects that constant ghost source for its whole window (DC
        # signal at the previous source position; measured 0.87-1.75%
        # seismogram contamination, growing with shot index and window).
        # reset_wavefields is the between-shots boundary: clear F here.
        # (The ROM path is immune: its From is fully rewritten each step.)
        self.F[:] = 0.0

        if self.solver_type.lower() in ("inversion","fwi") and resetall:
            # Reset Adjoint wavefield
            self.Padj[:] = 0.0
            # Reset Gradient
            self.grad[:] = 0.0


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

        Notes
        -----
        The three buffers are ROTATED rather than copied: Pn2 is fully rewritten
        by execute() before it is read again, so the old Pn0 buffer can take its
        place. This replaces two full-grid copies per time step (Pn0 <- Pn1 and
        Pn1 <- Pn2) by three pointer swaps. The float64 mirrors are rotated with
        them, which keeps them aligned with Pn0/Pn1: _cP2 is refreshed from Pn2
        at the end of execute(), and after the rotation it becomes _cP1.
        """

        self.Pn0, self.Pn1, self.Pn2 = self.Pn1, self.Pn2, self.Pn0
        self._cP0, self._cP1, self._cP2 = self._cP1, self._cP2, self._cP0


    def update_pressure_at_receivers(self, timesample=0, flag="forward"):
        """
        Updates the pressure values at receiver locations for a given time sample.
        In other words, it calculates the seismogram samples at each time step.

        This method calculates the pressure at specified receiver coordinates
        using the current wavefield (Pn2) and updates the pressure array `PAtRecvs`
        (the seismogram) for the given time sample.

        Parameters:
        -----------
        timesample : int
            The time sample index at which the pressure is being updated.
        flag : str
            Direction of propagation. Must be either "forward" or "backward".
            If "forward", self.PAtRecvs will be updated based on the position of the receivers,
            otherwise the position of the source(s) will be considered.
        """
        if flag.lower() not in ["forward", "backward"]:
            raise ValueError("flag must be 'forward' or 'backward'")

        if flag.lower() == "forward":
            self.PAtRecvs[timesample, :] = self._nodal_samples(self.Pn2, self._rcv_pointers())
        elif flag.lower() == "backward":
            self.PAtRecvs[timesample, :] = self._nodal_samples(self.Pn2, self._src_pointers())
        else:
            raise ValueError("flag must be 'forward' or 'backward'")

    def _rcv_pointers(self):
        cached = getattr(self, "_rcv_ptr", None)
        if cached is None or cached[2] is not self.RcvNodes:
            cached = self._rcv_ptr = (np.ascontiguousarray(self.RcvNodes),
                                      np.ascontiguousarray(self.RcvNodalWeights),
                                      self.RcvNodes)
        return cached

    def _src_pointers(self):
        cached = getattr(self, "_src_ptr", None)
        if cached is None or cached[2] is not self.SrcNodes:
            cached = self._src_ptr = (np.ascontiguousarray(self.SrcNodes),
                                      np.ascontiguousarray(self.SrcNodalWeights),
                                      self.SrcNodes)
        return cached

    @staticmethod
    def _nodal_samples(field, pointers):
        """Samples of ``field`` at every node set, weighted by its nodal weights.

        Equivalent to one ``np.dot`` per receiver over its (K+1)^2 nodes, but
        evaluated for all receivers at once: the per-call Python overhead of
        hundreds of length-9 dots per recorded sample dominated the seismogram
        extraction. The summation order may differ from ``np.dot``: samples
        agree to rounding (~1e-16 relative), not bit for bit.
        """
        nodes, weights, _ = pointers
        return np.einsum("ij,ij->i", field[nodes], weights)


    def save_snapshot(self, shot_id, cycle, comm, directory="ForwardWavefields"):
        """Store the current wavefield (forward pass) for the gradient."""
        store = self.__dict__.get("_snapshot_store")
        if store is None or store.directory != directory:
            store = self._snapshot_store = SnapshotStore(directory, comm.Get_rank())
        store.write(shot_id, cycle, self.Pn2)

    def pop_snapshot(self, shot_id, cycle):
        """Read back (and release) a snapshot stored by save_snapshot."""
        return self._snapshot_store.pop(shot_id, cycle)


    def get_pressure_at_receivers(self, comm=None):
        """
        Gather and broadcast pressure values at receivers across MPI ranks.

        In simpler terms it updates the pressure values at receiver locations
        across all MPI ranks. This way the value of solver.PAtRecvs is the same for all ranks.

        Parameters:
        -----------
        comm : MPI.Comm, optional
            MPI communicator for parallel execution. If None, the method assumes
            a single process and directly returns the local pressure values.

        Returns:
        --------
        numpy.ndarray
            The gathered and broadcasted pressure values at receivers.
        """
        if comm is None:
            # If no MPI communicator is provided, return local pressure values
            return self.PAtRecvs

        rank = comm.Get_rank()
        size = comm.Get_size()
        n_t = self.PAtRecvs.shape[0]

        # Only the columns this rank actually filled.  A receiver that falls
        # outside the local subdomain leaves its whole column at zero, so the
        # zero test identifies ownership without any extra bookkeeping, exactly
        # as the previous nonzero_columns test did.
        nz_cols = np.flatnonzero(np.any(self.PAtRecvs, axis=0))

        # Buffer-based transfer, no pickle.  The previous implementation did
        # comm.gather(self.PAtRecvs), i.e. a pickled ndarray of
        # Nt*nrcv*8 bytes per rank (46.8 MB for 15001 x 390): the root then had
        # to materialise size*46.8 MB in one message, which reached 3.0 GB at 64
        # ranks and overflowed the signed 32-bit length of the pickle buffer
        # ("SystemError: Negative size passed to PyBytes_FromStringAndSize").
        # Here the metadata (column indices) is a few hundred integers and the
        # payload is sent as raw float64, so the largest message is one rank's
        # share of the receivers whatever the rank count.
        all_cols = comm.gather(nz_cols, root=0)

        tag = 4711
        if rank == 0:
            pressure = np.zeros(self.PAtRecvs.shape, dtype=np.float64)
            # Rank 0 first, so that the rank-ordered overwrite of the previous
            # loop is reproduced when two ranks claim the same column.
            if len(nz_cols):
                pressure[:, nz_cols] = self.PAtRecvs[:, nz_cols]
            for src in range(1, size):
                cols = all_cols[src]
                if len(cols) == 0:
                    continue
                buf = np.empty((n_t, len(cols)), dtype=np.float64)
                comm.Recv(buf, source=src, tag=tag)
                pressure[:, cols] = buf
            comm.Bcast([pressure, MPI.DOUBLE], root=0)
        else:
            if len(nz_cols):
                comm.Send(np.ascontiguousarray(self.PAtRecvs[:, nz_cols]),
                          dest=0, tag=tag)
            pressure = np.empty(self.PAtRecvs.shape, dtype=np.float64)
            comm.Bcast([pressure, MPI.DOUBLE], root=0)

        return pressure


    def set_model_parametrization(self, modelparametrization):
        """
        Set the parametrization of the model used in the solver.

        TODO: In the future density parametrization will be added.

        Parameters
        -----------
            model : str
                Model used for the solver. It can be 'c', '1/c', '1/c2'.
        """

        assert modelparametrization in ("c", "1/c", "1/c2"), "Model must be 'c', '1/c', or '1/c2'."
        self.modelparametrization = modelparametrization


    def update_model(self, model, lowvalue=None, highvalue=None, comm=None):
        """
        Update the velocity from a global model array (one value per cell).

        Parameters:
        -----------
        model : numpy.ndarray
            Global model in the current parametrization ('c', '1/c' or '1/c2').
            The values of rank 0 are used on every rank.
        lowvalue, highvalue : float, optional
            Bounds applied to the model (in its parametrization) before the
            conversion to velocity. Ignored when None or not positive.
        comm : MPI.Comm, optional
            MPI communicator; None for a single process.
        """
        x = np.array(model, dtype=np.float64)
        if comm is not None:
            comm.Bcast(x, root=0)

        if lowvalue is not None and lowvalue > 0:
            np.clip(x, lowvalue, None, out=x)

        if highvalue is not None and highvalue > 0:
            np.clip(x, None, highvalue, out=x)

        if self.modelparametrization == "1/c2":
            x = np.sqrt(1/x)
        elif self.modelparametrization == "1/c":
            x = 1/x

        self.velocity = x[self.subdomain.glob_elems]


    def update_gradient(self, cycle, shot_id):
        """
        Updates the gradient for the inversion or FWI process.

        This method calls the `compute_gradient` function to calculate the gradient based on the
        current wavefield and the adjoint wavefield. The gradient is updated in-place
        in the `grad` attribute of the solver.

        Parameters:
        -----------
        cycle : int
            The current cycle of the inversion or FWI process.
        shot_id : int
            The shot identifier for which the gradient is being updated.
        comm : MPI.Comm, optional
            MPI communicator for parallel execution. If None, the method assumes a single process.
        typeWavefield : str, optional
            Specifies the type of wavefield to read. Options are:
            - "Full": Reads the full global wavefield data.
            - "Partial": Reads the partial wavefield data for each MPI rank.

        Notes:
        ------
        - This method is only applicable in "inversion" or "fwi" modes.
        - This method should be called during a backward pass of the simulation.
        """
        assert isinstance(self.solver_type, str) and self.solver_type.lower() in ("inversion", "fwi"), f"Gradient can only be updated in inversion or fwi mode. Current mode: {self.solver_type}"

        self.Padj = self.pop_snapshot(shot_id, cycle)

        # compute_gradient (numba) accumulates into `grad` in place; assigning
        # its return value back over self.grad would add a full pass over the
        # gradient array per recorded wavefield snapshot.
        compute_gradient(self.grad, self.Pn2, self.Pn1, self.Pn0, self.dt, self.Mterm, self.Padj, self.subdomain.Ix, self.subdomain.Iy, self.K)


    def gather_gradient(self, comm):
        """
        Gather the gradient of the current shot on rank 0.

        Returns
        -------
        numpy.ndarray or None
            Global gradient (one value per cell) scaled by dt_wavefield on
            rank 0, None on the other ranks.
        """
        rank = comm.Get_rank()
        root = 0

        if self.solver_type.lower() not in ("inversion", "fwi"):
            raise RuntimeError("The gradient is only available in inversion or fwi mode.")

        glob_elems = self.subdomain.get_global_elems(True) # Global elements relative to each process
        elements = self.subdomain.get_elems(True) # Local elements inside subdomain
        r_glob_elems = comm.gather(glob_elems, root=root)
        grad_all_ranks = comm.gather(self.grad[elements], root=root)

        if rank != root:
            return None

        grad_full = np.zeros((self.subdomain.Ixg*self.subdomain.Iyg), dtype=np.float64)
        for elems, values in zip(r_glob_elems, grad_all_ranks):
            grad_full[elems] = values
        # Weighting by dt_wavefield turns the sum over snapshots into the time integral.
        return self.dt_wavefield * grad_full


    def init_sponge_taper(self, sponge_width=0.1, sponge_factor=1.0, in_upper=False, v_max=0.0, export_taper=False, comm=None):
        """
        Calculates the sponge layer to apply to the wavefield in order to
        further attenuate outgoing waves.

        !!!!!! For the moment same size to both dimension: need to finish implementing

        Parameters:
        -----------
        sponge_width : float, optional
            The width of the sponge layer as a fraction of the total domain size.
            Default is 0.1 (10% of the total domain size).
            Upper part of the domain is not considered by default.
        sponge_factor : float, optional
            The factor by which the sponge layer attenuates the wavefield.
            Default is 1.0 (no attenuation).
        in_upper : bool, optional
            If True, the sponge layer is applied to the upper part of the domain.
            Default is False.
        v_max : float, optional
            The maximum velocity used to calculate the sponge layer.
            Default is 0.0 (no taper).
        export_taper : bool, optional
            If True, the taper values are exported to a hdf5 file.
            Default is False (no export).
        comm : MPI.Comm, optional
            MPI communicator for parallel execution. If None, the method assumes
            a single process.
        """
        assert 0 < sponge_width < 1, "sponge_width must be a positive float <1"

        glob_nodes = self.subdomain.get_global_nodes(True)
        nodes = self.subdomain.get_nodes(True)

        sponge_lx = int(round(sponge_width * self.subdomain.nxg))

        l_idx = 0
        for a in glob_nodes:
            a_i = a // self.subdomain.nxg # row index
            a_j = a % self.subdomain.nxg # column index
            dist_xmin = a_j
            dist_xmax = self.subdomain.nxg - a_j
            dist_ymax = self.subdomain.nyg - a_i
            dist = min(dist_xmin, dist_xmax, dist_ymax)
            if in_upper:
                dist_ymin = a_i
                dist = min(dist, dist_ymin)
            else:
                dist_ymin = 2*dist_ymax # Value just need to be bigger than dist_ymax

            dist_xmin = min(dist_xmin,dist_xmax)
            dist_ymin = min(dist_ymin,dist_ymax)
            if dist < sponge_lx:
                self.Taper[nodes[l_idx]] = np.exp((((3*v_max)/(2*sponge_lx))*np.log( sponge_factor )*pow((sponge_lx-dist)/sponge_lx, 2 ))*self.dt )

            l_idx += 1

        if export_taper:
            taper = np.zeros((self.subdomain.nxg*self.subdomain.nyg), dtype=np.float64)
            taper[glob_nodes] = self.Taper[nodes]
            if comm is not None:
                comm.Allreduce(MPI.IN_PLACE, taper, op=MPI.MAX)
            if comm is None or comm.Get_rank() == 0:
                os.makedirs("TaperDBG", exist_ok=True)
                with h5py.File("TaperDBG/spongeTaper.hdf5", "w") as h5f:
                    h5f.create_dataset("TaperValues", data=taper)
