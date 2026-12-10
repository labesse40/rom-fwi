import numba
import numpy as np
import scipy.sparse as sp
"""2D Spectral Element Method (SEM) Kernel.

This module provides the basis for solving 2D spectral element method (SEM) problems. 

Only acoustic wave equations are considered in this module.

The key features of this module include:
- Construction of global mass, stiffness, and damping matrices for SEM solvers.
- Implementation of Lagrange basis functions and their derivatives.
- Computation of Gauss-Lobatto quadrature points and weights for numerical integration.
Functions:
-----------
- delta(i, j):
    Computes the Kronecker delta, which is 1 if the two variables are equal, and 0 otherwise.
- lagrange_basis(x, i, nodes):
    Computes the Lagrange polynomial L_i(x) used in interpolation.
- derivative_lagrange_basis(x, i, nodes):
- gauss_lobatto_points_weights(n):
    Computes the Gauss-Lobatto quadrature points and weights on the interval [0, 1].
- buildMassAndStiffnessSEM(domain, model):
    Constructs the global mass and stiffness matrices for a 2D SEM solver.
- build_damping_sem(domain, model):
    Constructs the global damping matrix for a 2D SEM solver.
-----------
- domain: 
    An object containing domain properties such as element size, boundary conditions, and node mappings.
- model: 
    An object containing material properties such as velocity and density.
--------
- M: 
    Sparse global mass matrix.
- R: 
    Sparse global stiffness matrix.
- S: 
    Sparse global damping matrix.
--------
Authors:
- Author(s): Julien Besset (Major contributor), Victor Martins Gomes (Minor contributor)
- Institution: INRIA
- Contact Information: julien.besset@inria.fr
Date:
-----
- Created: 2024
- Last Modified: April 2025
-------------------------------------------
"""


@numba.njit
def delta(i, j):
    """
    Computes the Kronecker delta, which is a function of two variables 
    (i and j) that is 1 if the variables are equal, and 0 otherwise.
    
    Parameters:
        i (int): The first variable to compare.
        j (int): The second variable to compare.
    
    Returns:
        int: 1 if i equals j, otherwise 0.
    """
    if i == j:
        return 1
    else:
        return 0


@numba.njit
def lagrange_basis(x, i, nodes):
    """
    Computes the Lagrange polynomial L_i(x), which is used in interpolation.

    Parameters:
        x (float): The evaluation point.
        i (int): The index of the Lagrange basis polynomial.
        nodes (list or np.array): The interpolation nodes.

    Returns:
        float: The value of the Lagrange polynomial L_i(x) at the given point.
    """
    L_i = 1
    for j in range(len(nodes)):
        if j != i:
            L_i *= (x - nodes[j]) / (nodes[i] - nodes[j])
    return L_i


@numba.njit
def derivative_lagrange_basis(x, i, nodes):
    """
    Computes the derivative of the Lagrange polynomial L'_i(x).

    Parameters:
        x (float): The evaluation point.
        i (int): The index of the Lagrange basis polynomial.
        nodes (list or np.array): The interpolation nodes.

    Returns:
        float: The value of the derivative of the Lagrange polynomial L'_i(x) at the given point.
    """
    dl_dx_i = 0
    for j in range(len(nodes)):
        if j != i:
            term = 1 / (nodes[i] - nodes[j])
            for m in range(len(nodes)):
                if m != i and m != j:
                    term *= (x - nodes[m]) / (nodes[i] - nodes[m])

            dl_dx_i += term
    return dl_dx_i


@numba.njit
def _legendre(x, n):
    """Evaluate the Legendre polynomial P_n(x) via the three-term recurrence."""
    if n == 0:
        return 1.0
    p0 = 1.0
    p1 = x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2.0 * k - 1.0) * x * p1 - (float(k) - 1.0) * p0) / k
    return p1


@numba.njit
def _legendre_prime(x, n):
    """Evaluate P'_n(x) = n (P_{n-1}(x) - x P_n(x)) / (1 - x^2)."""
    if abs(x) >= 1.0:
        # P'_n(1) = n(n+1)/2, P'_n(-1) = (-1)^(n+1) n(n+1)/2
        sgn = 1.0 if x > 0.0 else (-1.0) ** (n + 1)
        return sgn * n * (n + 1.0) / 2.0
    p0 = 1.0
    p1 = x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2.0 * k - 1.0) * x * p1 - (float(k) - 1.0) * p0) / k
    # here p0 = P_{n-1}, p1 = P_n
    return n * (p0 - x * p1) / (1.0 - x * x)


@numba.njit
def gauss_lobatto_points_weights(n):
    """
    Returns the Legendre-Gauss-Lobatto points and weights on the interval [0, 1].

    The interior points are the roots of P'_n; the quadrature is exact for
    polynomials of degree <= 2n-1 and the weights sum to 1 (the length of [0,1]).

    Parameters:
        n (int): The degree of the polynomial (number of points = n + 1).

    Returns:
        points (np.array): Legendre-Gauss-Lobatto points on [0, 1], ascending.
        weights (np.array): Associated weights.
    """
    points = np.zeros(n + 1)
    weights = np.zeros(n + 1)
    points[0] = 0.0
    points[n] = 1.0
    if n == 1:
        weights[0] = 0.5
        weights[n] = 0.5
        return points, weights

    # Interior LGL points: roots of P'_n on (-1, 1). Each simple root is
    # bracketed by a sign change of P'_n on the scan grid, then refined by
    # bisection. Grid fine enough to separate the closest pair of roots
    # (LGL interior spacing is O(1/n^2) near the endpoints).
    ngrid = 8 * n * n
    if ngrid < 256:
        ngrid = 256
    dx = 2.0 / ngrid
    found = 0
    x_prev = -1.0 + dx
    f_prev = _legendre_prime(x_prev, n)
    for g in range(2, ngrid):
        x_cur = -1.0 + g * dx
        f_cur = _legendre_prime(x_cur, n)
        if f_prev == 0.0:
            points[1 + found] = 0.5 * (x_prev + 1.0)
            found += 1
        elif f_prev * f_cur < 0.0:
            lo = x_prev
            hi = x_cur
            flo = f_prev
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fmid = _legendre_prime(mid, n)
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    flo = fmid
            points[1 + found] = 0.5 * (0.5 * (lo + hi) + 1.0)
            found += 1
        x_prev = x_cur
        f_prev = f_cur
    if found != n - 1:
        raise ValueError("Legendre-Gauss-Lobatto point detection failed")

    # LGL weights on [0, 1]: w_i = 1 / (n (n+1) P_n(x_i)^2)
    for i in range(n + 1):
        x = 2.0 * points[i] - 1.0
        pn = _legendre(x, n)
        weights[i] = 1.0 / (n * (n + 1) * pn * pn)

    return points, weights


@numba.njit
def lagrange_nodal_weights(K, ix, iy):
    """
    Computes the nodal weights using the Lagrange basis, considering a point
    located at (ix,iy) inside the reference spectral element, (ix,iy) in [0,1]^2.
    Parameters:
    - K (int): The polynomial degree considered.
    - ix (np.array): The x-coordinate inside the element.
    - iy (np.array): The y-coordinate inside the element.
    Returns:
    - NodalWeigths (np.array): The Lagrange nodal weights for the 2D SEM solver.
    """
    points, _ = gauss_lobatto_points_weights(K)
    NodalWeights = np.zeros((K+1)**2)
    for k1 in range(K+1):
        for k2 in range(K+1):
            NodalWeights[k2 + (K+1)*k1] = lagrange_basis(ix,k1,points) * lagrange_basis(iy,k2,points)

    return NodalWeights


@numba.njit
def static_build_mass_acoustic_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h, m):
    """
    Constructs the global mass matrix for a 2D spectral element method (SEM) solver.

    This function constructs the mass matrix for a 2D SEM solver by computing the outer product
    of the 1D mass matrices for each polynomial degree and combining them into a 2D mass matrix.

    Parameters:
    - K (int): The polynomial degree considered.
    - points (np.array): Gauss-Lobatto points on [0, 1].
    - weights (np.array): Associated weights for the Gauss-Lobatto quadrature.
    - Ix (int): The number of elements in the x-direction.
    - Iy (int): The number of elements in the y-direction.
    - bound_cond (str): The type of boundary condition (only "dirichlet" accepted here).
    - bound_nodes (np.array): The indices of the boundary nodes.
    - h (float): The element size.
    - m (np.array): The material properties for the mass matrix.
    Returns:
    - data_m (np.array): The mass matrix for the 2D SEM solver, flattened into a 1D array.
    - col_m (np.array): Column indices for the sparse matrix representation.
    - row_m (np.array): Row indices for the sparse matrix representation.
    """
    
    Mc1D  = np.zeros((K+1,K+1))

    for k in range(K+1):
        for kk in range(K+1):
            for i in range(K+1):
                Mc1D[k,kk] += weights[i] * lagrange_basis(points[i], k, points) * lagrange_basis(points[i], kk, points)

    Mc = np.zeros(((K+1)**2,(K+1)**2)) # 2D mass matrix

    for k1 in range(K+1):
        for k2 in range(K+1):
            k = k1+(K+1)*k2
            for k1p in range(K+1):
                for k2p in range(K+1):
                    kp = k1p+(K+1)*k2p
                    Mc[kp,k] = Mc1D[k1p,k1]*Mc1D[k2p,k2]

    row_m = np.zeros(Ix*Iy*(K+1)**4)
    col_m = np.zeros(Ix*Iy*(K+1)**4)
    data_m = np.zeros(Ix*Iy*(K+1)**4)

    nx = int(Ix*K + 1)
    i=0
    for i1 in range(Ix):
        for i2 in range(Iy):
            for k1p in range(K+1):
                for k2p in range(K+1):
                    kp = k1p+(K+1)*k2p
                    for k1 in range(K+1):
                        for k2 in range(K+1):
                            k = k1+(K+1)*k2
                            col_m[i] = int(nx*(i2*K+k2)+i1*K+k1)
                            row_m[i] = int(nx*(i2*K+k2p)+i1*K+k1p)

                            data_m[i] = h**2*m[i1,i2]*Mc[kp,k]
                            if bound_cond == "dirichlet":
                                if row_m[i] in bound_nodes:
                                    if col_m[i] == row_m[i]:
                                        data_m[i] = 1
                                    else:
                                        data_m[i] = 0
                            i = i+1

    return data_m, col_m, row_m


def build_mass_acoustic_sem(domain, model):
    """
    Constructs the global mass matrix for a 2D spectral element method (SEM) solver.

    Accounts for the material properties of the model, such as velocity and density.

    Parameters:
    - domain: Object containing domain properties (e.g., element size, boundary conditions, and node mappings).
    - model: Object containing material properties (e.g., velocity, density).

    Returns:
    - M: Sparse global mass matrix.
    """
      
    K = domain.K

    points, weights = gauss_lobatto_points_weights(K)
    
    Ix = domain.Ix
    Iy = domain.Iy

    h = domain.h
    m = model
    bound_cond = domain.boundary_conditions
    bound_nodes = domain.boundary_nodes
    bound_nodes = np.array(bound_nodes, dtype=np.int64)  # Ensure it's a NumPy array to avoid Numba issues

    data_m, col_m, row_m = static_build_mass_acoustic_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h, m)
    M = sp.csc_matrix((data_m,(row_m,col_m)),shape=((Ix*K+1)*(Iy*K+1),(Ix*K+1)*(Iy*K+1)), dtype=np.float64)
    # The assembly emits one (K+1)^2 x (K+1)^2 block per element, so the stored
    # pattern is Ix*Iy*(K+1)^4 entries whatever the quadrature: for K=2 on a
    # 200x100 mesh that is 1 282 401 entries, of which only ~1.1e5 carry a
    # non-zero. Dropping the explicit zeros leaves the operator unchanged but
    # removes them from every later sparse product: the per-step mass matvec,
    # the M + dt/2 S sparse addition and the SuperLU factorization of the
    # resulting matrix.
    M.eliminate_zeros()

    return M


@numba.njit
def static_build_stiffness_acoustic_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes):
    """
    Constructs the global stiffness matrix for a 2D spectral element method (SEM) solver.

    This function constructs the stiffness matrix for a 2D SEM solver by computing the outer product
    of the 1D stiffness and mass matrices for each polynomial degree and combining them into a 2D stiffness matrix.
    The resulting stiffness matrix is then flattened into a 1D array for efficient storage and computation.

    Parameters:
    - K (int): The polynomial degree considered.
    - points (np.array): Gauss-Lobatto points on [0, 1].
    - weights (np.array): Associated weights for the Gauss-Lobatto quadrature.
    - Ix (int): The number of elements in the x-direction.
    - Iy (int): The number of elements in the y-direction.
    - bound_cond (str): The type of boundary condition (only "dirichlet" accepted here).
    - bound_nodes (np.array): The indices of the boundary nodes.
    Returns:
    - data_k (np.array): The stiffness matrix for the 2D SEM solver, flattened into a 1D array.
    - row_m (np.array): Row indices for the sparse matrix representation.
    - col_m (np.array): Column indices for the sparse matrix representation.
    """
    Mc1D  = np.zeros((K+1,K+1))
    Kc1D  = np.zeros((K+1,K+1))

    for k in range(K+1):
        for kk in range(K+1):
            for i in range(K+1):
                Mc1D[k,kk] += weights[i] * lagrange_basis(points[i], k, points) * lagrange_basis(points[i], kk, points)
                Kc1D[k,kk] += weights[i] * derivative_lagrange_basis(points[i], k, points) * derivative_lagrange_basis(points[i], kk, points)

    Kcy = np.zeros(((K+1)**2,(K+1)**2)) # 2D stiffness matrix in the y-direction
    Kcx = np.zeros(((K+1)**2,(K+1)**2)) # 2D stiffness matrix in the x-direction
    Kc = np.zeros(((K+1)**2,(K+1)**2)) # 2D stiffness matrix

    for k1 in range(K+1):
        for k2 in range(K+1):
            k = k1+(K+1)*k2
            for k1p in range(K+1):
                for k2p in range(K+1):
                    kp = k1p+(K+1)*k2p
                    Kcx[kp,k] = Kc1D[k1p,k1]*Mc1D[k2p,k2]
                    Kcy[kp,k] = Kc1D[k2p,k2]*Mc1D[k1p,k1]

    Kc = Kcx+Kcy

    row_m = np.zeros(Ix*Iy*(K+1)**4)
    col_m = np.zeros(Ix*Iy*(K+1)**4)
    data_k = np.zeros(Ix*Iy*(K+1)**4)

    nx = int(Ix*K + 1)
    i=0
    for i1 in range(Ix):
        for i2 in range(Iy):
            for k1p in range(K+1):
                for k2p in range(K+1):
                    kp = k1p+(K+1)*k2p
                    for k1 in range(K+1):
                        for k2 in range(K+1):
                            k = k1+(K+1)*k2
                            col_m[i] = int(nx*(i2*K+k2)+i1*K+k1)
                            row_m[i] = int(nx*(i2*K+k2p)+i1*K+k1p)

                            data_k[i] = Kc[kp,k]
                            if bound_cond == "dirichlet":
                                if row_m[i] in bound_nodes:
                                    if col_m[i] == row_m[i]:
                                        data_k[i] = 1
                                    else:
                                        data_k[i] = 0
                            i = i+1

    return data_k, row_m, col_m


def build_stiffness_acoustic_sem(domain):
    """
    Constructs the global stiffness matrix for a 2D spectral element method (SEM) acoustic solver.

    Notice that in the acoustic case, the stiffness matrix does not depend on the physical model.
    
    Parameters:
    - domain: Object containing domain properties (e.g., element size, boundary conditions, and node mappings).

    Returns:
    - R: Sparse global stiffness matrix.
    """  
    K = domain.K

    points, weights = gauss_lobatto_points_weights(K)

    Ix = domain.Ix
    Iy = domain.Iy

    bound_cond = domain.boundary_conditions
    bound_nodes = domain.boundary_nodes
    bound_nodes = np.array(bound_nodes, dtype=np.int64)  # Ensure it's a NumPy array to avoid Numba issues

    data_k, row_m, col_m = static_build_stiffness_acoustic_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes)
    # CSR: R is only ever applied to vectors (time stepping, Gram-Schmidt
    # projections); CSR row-major storage makes those matvecs contiguous.
    # The mass/damping matrices stay CSC for the SuperLU factorization.
    R = sp.csr_matrix((data_k,(row_m,col_m)),shape=((Ix*K+1)*(Iy*K+1),(Ix*K+1)*(Iy*K+1)), dtype=np.float64)

    return R


@numba.njit
def static_build_mass_term_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h):
    """ 
    Constructs the global mass matrix term for a 2D spectral element method (SEM) solver.

    This function constructs the mass matrix term for a 2D SEM solver by computing the outer product
    of the 1D mass matrices for each polynomial degree and combining them into a 2D mass matrix.
    The resulting mass matrix is then flattened into a 1D array for efficient storage and computation.

    Parameters:
    - K (int): The polynomial degree considered.
    - points (np.array): Gauss-Lobatto points on [0, 1].
    - weights (np.array): Associated weights for the Gauss-Lobatto quadrature.
    - Ix (int): The number of elements in the x-direction.
    - Iy (int): The number of elements in the y-direction.
    - bound_cond (str): The type of boundary condition (only "dirichlet" accepted here).
    - bound_nodes (np.array): The indices of the boundary nodes.
    - h (float): The element size.
    Returns:
    - data_m (np.array): The mass matrix term for the 2D SEM solver, flattened into a 1D array.
    """
    Mc1D  = np.zeros((K+1,K+1))

    for k in range(K+1):
       for i in range(K+1):
            Mc1D[k,k] += weights[i] * lagrange_basis(points[i], k, points) * lagrange_basis(points[i], k, points)

    Mc = np.zeros(((K+1)**2,(K+1)**2)) # 2D mass matrix

    for k1 in range(K+1):
        for k2 in range(K+1):
            k =  k1+(K+1)*k2
            Mc[k,k] = Mc1D[k1,k1]*Mc1D[k2,k2]

    data_m = np.zeros((Ix*K+1)*(Iy*K+1))

    nx = int(Ix*K + 1)
    for i1 in range(Ix):
        for i2 in range(Iy):
            for k1p in range(K+1):
                for k2p in range(K+1):
                    kp = k1p+(K+1)*k2p
                    kg = int(nx*(i2*K+k2p)+i1*K+k1p)

                    data_m[kg] += h**2*Mc[kp,kp]

                    if bound_cond == "dirichlet" and kg in bound_nodes:
                        data_m[kg] = 1

    return data_m


def build_local_mass_term_sem(domain):
    """
    Element-local mass term of the gradient: h^2 * w_k1 * w_k2 for the local
    node (k1, k2) of an element, flattened as k1 + (K+1)*k2.

    The derivative of the mass matrix with respect to the parameter of
    element e only involves element e, so each node of e must be weighted by
    its quadrature weight IN e -- not by the assembled (global) mass of
    build_mass_term_sem, which sums the contributions of every element sharing
    the node and over-counts the edge and corner nodes (x2 and x4 at K=2,
    i.e. a gradient ~16/9 too large for smooth fields).
    """
    K = domain.K
    points, weights = gauss_lobatto_points_weights(K)
    Mc1D = np.zeros(K+1)
    for k in range(K+1):
        for i in range(K+1):
            Mc1D[k] += weights[i] * lagrange_basis(points[i], k, points)**2
    h = domain.h
    local = np.zeros((K+1)**2)
    for k1 in range(K+1):
        for k2 in range(K+1):
            local[k1+(K+1)*k2] = h**2 * Mc1D[k1] * Mc1D[k2]
    return local


def build_mass_term_sem(domain):
    """
    Constructs the global mass matrix term for a 2D spectral element method (SEM) solver.

    Parameters:
    - domain: Object containing domain properties (e.g., element size, boundary conditions, and node mappings).

    Returns:
    - M: Sparse global mass term matrix.
    """    
    K = domain.K

    points, weights = gauss_lobatto_points_weights(K)

    Ix = domain.Ix
    Iy = domain.Iy

    h = domain.h
    bound_cond = domain.boundary_conditions
    bound_nodes = domain.boundary_nodes
    bound_nodes = np.array(bound_nodes, dtype=np.int64)  # Ensure it's a NumPy array to avoid Numba issues

    data_m = static_build_mass_term_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h)

    return data_m


@numba.njit
def static_build_damping_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h, m):
    """
    Constructs the global damping matrix for a 2D spectral element method (SEM) solver.

    This function constructs the damping matrix for a 2D SEM solver considering absorbing boundary conditions (abc).
    The resulting damping matrix is then flattened into a 1D array for efficient storage and computation.
    Parameters:
    - K (int): The polynomial degree considered.
    - points (np.array): Gauss-Lobatto points on [0, 1].
    - weights (np.array): Associated weights for the Gauss-Lobatto quadrature.
    - Ix (int): The number of elements in the x-direction.
    - Iy (int): The number of elements in the y-direction.
    - bound_cond (str): The type of boundary condition (only "abc" accepted here).
    - bound_nodes (np.array): The indices of the boundary nodes.
    - h (float): The element size.
    - m (np.array): The material properties for the damping term.
    Returns:
    - data_s (np.array): The damping matrix term for the 2D SEM solver, flattened into a 1D array.
    - row_m (np.array): Row indices for the sparse matrix representation.
    - col_m (np.array): Column indices for the sparse matrix representation.
    """
    Mc1D  = np.zeros((K+1,K+1))

    for k in range(K+1):
        for kk in range(K+1):
            for i in range(K+1):
                Mc1D[k,kk] += weights[i] * lagrange_basis(points[i], k, points) * lagrange_basis(points[i], kk, points)

    # Boolean lookup of the boundary rows. The assembly used to test
    # `row_m[i] in bound_nodes` once per emitted entry -- a linear scan of the
    # boundary-node array, i.e. 1.3e6 scans of a few hundred integers on a
    # 200x100 mesh -- which alone dominated this function.
    ny_nodes = int(Iy*K + 1)
    is_bound = np.zeros(int(Ix*K + 1) * ny_nodes, dtype=np.bool_)
    for b in range(bound_nodes.shape[0]):
        is_bound[bound_nodes[b]] = True

    # The damping term is non-zero only on an absorbing edge, and an element
    # that touches no edge contributes explicit zeros only: skip it. The
    # emitted entries are packed from the start of the buffers and the arrays
    # are truncated on return, so neither the zeros nor the skipped elements
    # are ever allocated for.
    cap = Ix * Iy * (K + 1) ** 4
    row_m = np.zeros(cap)
    col_m = np.zeros(cap)
    data_s = np.zeros(cap)

    nx = int(Ix*K + 1)
    i = 0
    if bound_cond == "abc":
        for i1 in range(Ix):
            on_v_elem = (i1 == 0) or (i1 == Ix - 1)
            for i2 in range(Iy):
                on_h_elem = (i2 == 0) or (i2 == Iy - 1)
                if not (on_v_elem or on_h_elem):
                    continue
                for k1p in range(K+1):
                    for k2p in range(K+1):
                        kp = k1p+(K+1)*k2p
                        # Edge-aware one-dimensional boundary mass:
                        #  - horizontal edges (y = 0 and y = Ly): mass along x
                        #  - vertical edges   (x = 0 and x = Lx): mass along y
                        # Corner nodes lie on two edges and receive both shares.
                        on_h = (k2p == 0 and i2 == 0) or (k2p == K and i2 == Iy - 1)
                        on_v = (k1p == 0 and i1 == 0) or (k1p == K and i1 == Ix - 1)
                        if not (on_h or on_v):
                            continue
                        row = int(nx*(i2*K+k2p)+i1*K+k1p)
                        if not is_bound[row]:
                            continue
                        for k1 in range(K+1):
                            for k2 in range(K+1):
                                k = k1+(K+1)*k2
                                col_m[i] = int(nx*(i2*K+k2)+i1*K+k1)
                                row_m[i] = row
                                val = 0.0
                                if on_h:
                                    val += Mc1D[k1p,k1]*delta(k2p,k2)
                                if on_v:
                                    val += Mc1D[k2p,k2]*delta(k1p,k1)
                                data_s[i] = h*val*m[i1,i2]
                                i = i+1

    return data_s[:i], row_m[:i], col_m[:i]


def build_damping_sem(domain, model):
    """
    Constructs the global damping matrix for a 2D spectral element method (SEM) solver.

    Parameters:
    - domain: Object containing domain properties (e.g., boundary conditions and node mappings).
    - model: Object containing material properties.

    Returns:
    - S: Sparse global damping matrix.
    """
    K = domain.K
    bound_cond = domain.boundary_conditions

    points, weights = gauss_lobatto_points_weights(K)
    
    bound_nodes = domain.boundary_nodes
    # Remove upper nodes if the domain has a free surface condition
    if domain.freesurface:
        bound_nodes = bound_nodes[~np.isin(bound_nodes,domain.upper_nodes)]
    bound_nodes = np.array(bound_nodes, dtype=np.int64)  # Ensure it's a NumPy array to avoid Numba issues

    Ix = domain.Ix
    Iy = domain.Iy

    h = domain.h
    m = model

    data_s, row_m, col_m = static_build_damping_sem(K, points, weights, Ix, Iy, bound_cond, bound_nodes, h, m)

    S = sp.csc_matrix((data_s,(row_m,col_m)),shape=((Ix*K+1)*(Iy*K+1),(Ix*K+1)*(Iy*K+1)), dtype=np.float64)
    # The damping matrix only carries entries on the absorbing edges: on the
    # same 200x100 K=2 mesh the assembly stores 1 282 401 entries of which 985
    # are non-zero. Without this the per-step damping matvec walks 1.3e6
    # entries to do 985 multiply-adds, and every one of those explicit zeros
    # is paid for again by M + dt/2 S and by the LU factorization.
    S.eliminate_zeros()

    return S


@numba.njit
def compute_gradient(grad, Pn2, Pn1, Pn0, dt, Mterm, Padj, Ix, Iy, K):
    """
    Computes the gradient in the context of a FWI (Full Waveform Inversion) or inversion problem.
    
    This function computes the gradient by combining the adjoint wavefield and the forward wavefield.
    It reads the forward wavefield from a file, calculates the second derivative of the adjoint wavefield,
    and updates the gradient using the mass matrix.

    Parameters:
    - grad (np.array): The gradient to be updated.
    - Pn2 (np.array): The adjoint wavefield at the current time step.
    - Pn1 (np.array): The adjoint wavefield at the previous time step.
    - Pn0 (np.array): The adjointwavefield at the time step before the previous one.
    - dt (float): The time step size.
    - Mterm (np.array): Element-local mass term, (K+1)^2 values indexed k1 + (K+1)*k2
      (build_local_mass_term_sem).
    - Padj (np.array): The forward wavefield at the current time step.
    - Ix (int): The number of elements in the x-direction.
    - Iy (int): The number of elements in the y-direction.
    - K (int): The polynomial degree of the spectral elements.
    Returns:
    - grad: The calculated gradient.
    """        
    nx = int(Ix*K + 1)

    # 2nd derivative of adjoint wavefield multiplied by the forward wavefield and the mass matrix term.
    for e1 in range(Ix): 
        for e2 in range(Iy):
            for k1 in range(K+1):
                for k2 in range(K+1):
                    e = int(e1+Ix*e2) # ele2ele
                    n = int(nx*(e2*K+k2)+e1*K+k1) # loc2glob
                    grad[e] += (Pn2[n] - 2*Pn1[n] + Pn0[n]) / (dt**2) * Padj[n] * Mterm[k1+(K+1)*k2]

    return grad

@numba.njit(cache=True)
def csr_matvec(indptr, indices, data, x, out):
    """out = A @ x for a CSR matrix, written into the caller's buffer.

    Reproduces scipy's ``csr_matvec`` accumulation order exactly (each row is
    summed sequentially over its own entries, the row result overwriting
    ``out[i]``), so the result is bit-identical to ``A @ x`` while avoiding
    scipy's per-call output allocation.
    """
    n_rows = out.shape[0]
    for i in range(n_rows):
        acc = 0.0
        for jj in range(indptr[i], indptr[i + 1]):
            acc += data[jj] * x[indices[jj]]
        out[i] = acc


@numba.njit(cache=True)
def csc_matvec(indptr, indices, data, x, out):
    """out = A @ x for a CSC matrix, written into the caller's buffer.

    Reproduces scipy's ``csc_matvec`` accumulation order exactly (the output is
    zeroed, then each column contributes column-by-column), so the result is
    bit-identical to ``A @ x``. ``out`` must not alias ``x``.
    """
    n_rows = out.shape[0]
    for i in range(n_rows):
        out[i] = 0.0
    n_cols = indptr.shape[0] - 1
    for j in range(n_cols):
        xj = x[j]
        for jj in range(indptr[j], indptr[j + 1]):
            out[indices[jj]] += data[jj] * xj
