"""Validation numerique du solveur SEM 2D du depot (via sem2d_depot.py) : python tests_sem2d.py (ou pytest tests_sem2d.py).

Ne sont gardes que les tests realisables avec le solveur du depot (elements carres, ABC sur toutes les aretes,
vitesse constante par element, champs en float32).
"""
import numpy as np

from sem2d_depot import CartesianQuadMesh, SEM2DSolver
from utilities2D.sem.kernels import derivative_lagrange_basis, gauss_lobatto_points_weights


def test_gll_and_derivative():
    """Points et poids GLL du depot sur [0, 1] : exacts jusqu'au degre 2r-1 ; derivee de Lagrange exacte jusqu'a r."""
    for r in (1, 2, 4, 7, 10):
        x, w = gauss_lobatto_points_weights(r)
        d = np.array([[derivative_lagrange_basis(xp, i, x) for i in range(r + 1)] for xp in x])
        assert abs(w.sum() - 1) < 1e-13
        for p in range(2 * r):                                       # int_0^1 x^p = 1 / (p + 1)
            assert abs(w @ x**p - 1 / (p + 1)) < 1e-12
        for p in range(r + 1):
            ref = p * x ** (p - 1) if p > 0 else np.zeros_like(x)
            assert np.allclose(d @ x**p, ref, atol=1e-9)


def test_wave_energy_conservation_and_cfl():
    """Energie discrete conservee (Neumann, sans source) ; instabilite au-dela de la CFL.
    Champs en float32 dans le depot : energie conservee a ~4e-7 pres (1e-15 en float64), tolerance 1e-6."""
    mesh = CartesianQuadMesh((4, 4), 4)
    s = SEM2DSolver(mesh, 1.3)
    x, y = mesh.coordinates.T
    u0 = np.exp(-((x - .4) ** 2 + (y - .6) ** 2) / 0.01)
    dt = s.stable_dt(0.9)
    traj = list(s.simulate(u0, dt, 600))
    E = np.array([s.energy(traj[n + 1], traj[n], dt) for n in range(len(traj) - 1)])
    print(f"  energie: variation relative = {abs(E.max() - E.min()) / E[0]:.2e}, dt_stable={dt:.3e}")
    assert abs(E.max() - E.min()) / E[0] < 1e-6
    assert np.abs(traj[-1]).max() < 5                                    # stable
    big = s.stable_dt(1.0) * 1.05                                        # au-dela de la CFL : explose
    rng = np.random.default_rng(1)
    with np.errstate(all="ignore"):
        last = list(s.simulate(rng.standard_normal(mesh.ndof), big, 2000))[-1]
        m = np.abs(last).max()
    assert (not np.isfinite(m)) or m > 1e3                                # instable au-dela de la CFL


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
            print("  OK")
