r"""Ordres de convergence en temps et en espace du solveur SEM 2D du depot (via sem2d_depot.py).

    python convergence_sem2d.py

Les parametres sont en tete de fichier ; la figure (PNG) et les donnees (NPZ) sont ecrites dans
``convergence_sem2D_results/``. Dans les deux etudes : Dirichlet sur les 4 aretes, vitesse c constante.

TEMPS (ordre attendu : 2, leapfrog)
    Mode propre u = cos(w t) sin(pi x / lx) sin(2 pi y / ly), w = c pi sqrt(1/lx^2 + 4/ly^2), maillage fixe
    assez fin pour que l'erreur en espace soit negligeable.

ESPACE (ordre attendu : 2 pour r = 1, r + 2 pour r >= 2)
    Solution fabriquee u = t^2 sin(a x) sin(b y), f = (2 / c^2 + (a^2 + b^2) t^2) sin(a x) sin(b y).
    Le leapfrog est exact pour un polynome de degre 2 en t : il ne reste que l'erreur en espace, quel que soit dt.
    L'ordre depasse r + 1 car l'erreur est mesuree aux noeuds GLL, ou la solution est superconvergente.

Erreur : norme L2 relative discrete (poids GLL) a l'instant final.

LIMITES DU SOLVEUR DU DEPOT
    * champs en float32 : l'arrondi s'accumule avec le nombre de pas. Il limite le raffinement en dt, et l'erreur en
      espace plafonne vers 3e-7 ; les points sous PLANCHER ne sont ni traces ni utilises pour l'ordre
      (ils restent dans les tableaux et le NPZ) ;
    * vitesse constante par element : une vitesse c(x, y) lisse ajouterait une erreur de modele en O(h^2) qui
      masquerait l'ordre de la SEM, d'ou le choix de c constant.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sem2d_depot import FACES, CartesianQuadMesh, SEM2DSolver

# ----------------------------------------------------------------------------- parametres
SORTIE = Path(__file__).resolve().parent / "convergence_sem2D_results"
T_FINAL = 1.0

# etude en temps
LONGUEURS_T = (1.0, 1.2)
ELEMENTS_T = (5, 6)                 # elements carres de cote 0.2
DEGRE_T = 5
C_T = 1.5
PAS_T = (110, 160, 240, 360, 500)   # nombres de pas (dt = T_FINAL / pas) : >= 105 (CFL), <= ~500 (arrondi float32)

# etude en espace (domaine [0, 1]^2)
DEGRES_H = (1, 2, 3, 4)
ELEMENTS_H = (4, 8, 16, 32)         # maillages n x n (h = 1 / n)
C_H = 1.0
SECURITE_CFL = 0.9
PLANCHER = 1e-6                     # en dessous, l'arrondi float32 domine


# ----------------------------------------------------------------------------- outils
def final_error(solver: SEM2DSolver, initial: np.ndarray, exact: np.ndarray, steps: int, source=None) -> float:
    """Erreur L2 relative a T_FINAL apres `steps` pas de temps."""
    for u in solver.simulate(initial, T_FINAL / steps, steps, source=source):
        pass
    w = solver.ops.W
    return float(np.sqrt(w @ (u - exact) ** 2 / (w @ exact ** 2)))


def local_orders(p: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Ordres entre valeurs successives du parametre p (dt ou h)."""
    return np.log(e[:-1] / e[1:]) / np.log(p[:-1] / p[1:])


def fitted_order(p: np.ndarray, e: np.ndarray) -> float:
    """Pente de log(e) en fonction de log(p)."""
    return float(np.polyfit(np.log(p), np.log(e), 1)[0])


def expected_space_order(degree: int) -> int:
    return 2 if degree == 1 else degree + 2


# ----------------------------------------------------------------------------- etudes
def time_study() -> tuple[np.ndarray, np.ndarray]:
    """(dt, erreurs) pour le mode propre."""
    lx, ly = LONGUEURS_T
    mesh = CartesianQuadMesh(ELEMENTS_T, DEGRE_T, LONGUEURS_T)
    solver = SEM2DSolver(mesh, C_T, dirichlet_faces=FACES)
    dt = T_FINAL / np.array(PAS_T)
    dt_max = solver.stable_dt(1.0)
    if dt.max() > dt_max:
        raise ValueError(f"PAS_T : dt = {dt.max():.2e} depasse la limite CFL {dt_max:.2e}")

    x, y = mesh.coordinates.T
    mode = np.sin(np.pi * x / lx) * np.sin(2 * np.pi * y / ly)
    omega = C_T * np.pi * np.sqrt(1 / lx ** 2 + 4 / ly ** 2)
    exact = np.cos(omega * T_FINAL) * mode
    return dt, np.array([final_error(solver, mode, exact, steps) for steps in PAS_T])


def space_error(degree: int, n: int) -> float:
    """Erreur pour la solution fabriquee, maillage n x n de degre `degree`."""
    a, b = 2 * np.pi, 3 * np.pi

    def phi(x, y):
        return np.sin(a * x) * np.sin(b * y)

    def source(x, y, t):
        return (2 / C_H ** 2 + (a ** 2 + b ** 2) * t ** 2) * phi(x, y)

    mesh = CartesianQuadMesh((n, n), degree)
    solver = SEM2DSolver(mesh, C_H, dirichlet_faces=FACES)
    steps = int(np.ceil(T_FINAL / solver.stable_dt(SECURITE_CFL)))
    exact = T_FINAL ** 2 * phi(*mesh.coordinates.T)
    return final_error(solver, np.zeros(mesh.ndof), exact, steps, source)


def space_study() -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """(h, {degre: erreurs})."""
    h = 1 / np.array(ELEMENTS_H)
    return h, {r: np.array([space_error(r, n) for n in ELEMENTS_H]) for r in DEGRES_H}


# ----------------------------------------------------------------------------- sorties
def print_table(title: str, name: str, p: np.ndarray, e: np.ndarray) -> None:
    print(f"\n{title}\n  {name:>9} |  erreur L2 | ordre")
    for pk, ek, q in zip(p, e, ["    -", *(f"{q:5.2f}" for q in local_orders(p, e))]):
        print(f"  {pk:9.3e} | {ek:10.3e} | {q}")


def plot_convergence(ax, p: np.ndarray, e: np.ndarray, expected: int, floor: float = 0.0, label: str = "") -> None:
    """Points d'erreur au-dessus de `floor` et droite de pente `expected`, ancree au dernier point."""
    p, e = p[e > floor], e[e > floor]
    ax.loglog(p, e, "o-", label=f"{label}ordre {fitted_order(p, e):.2f} (attendu {expected})")
    ax.loglog(p, e[-1] * (p / p[-1]) ** expected, "k:", lw=1.2, zorder=3)


def make_figure(path: Path, dt: np.ndarray, e_time: np.ndarray, h: np.ndarray, e_space: dict) -> None:
    fig, (ax_t, ax_h) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    plot_convergence(ax_t, dt, e_time, expected=2)
    ax_t.set_ylim(1e-5, 1e-3)
    ax_t.set_xticks(dt, [f"1/{n}" for n in PAS_T])
    ax_t.set(xlabel="dt", title=f"Convergence en temps (r = {DEGRE_T})")

    for r, e in e_space.items():
        plot_convergence(ax_h, h, e, expected_space_order(r), PLANCHER, label=f"r = {r} : ")
    ax_h.set_ylim(PLANCHER, 1)
    ax_h.set_xticks(h, [f"1/{n}" for n in ELEMENTS_H])
    ax_h.set(xlabel="h", title="Convergence en espace")

    for ax in (ax_t, ax_h):
        ax.minorticks_off()
        ax.set_ylabel("erreur L2 relative")
        ax.grid(alpha=0.3)
    ax_t.legend()
    ax_h.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Solveur SEM 2D, equation des ondes (pointilles : pente attendue)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    dt, e_time = time_study()
    print_table(f"TEMPS, degre {DEGRE_T} (ordre attendu : 2)", "dt", dt, e_time)
    h, e_space = space_study()
    for r, e in e_space.items():
        print_table(f"ESPACE, degre {r} (ordre attendu : {expected_space_order(r)})", "h", h, e)

    SORTIE.mkdir(parents=True, exist_ok=True)
    make_figure(SORTIE / "convergence_wave_equation.png", dt, e_time, h, e_space)
    np.savez_compressed(SORTIE / "convergence_wave_equation.npz", dt=dt, erreur_temps=e_time, h=h,
                        **{f"erreur_espace_r{r}": e for r, e in e_space.items()})
    print(f"\nResultats : {SORTIE}")


if __name__ == "__main__":
    main()
