r"""Ordre de convergence du solveur SEM 2D du depot (utilities2D, via sem2d_depot.py), equation des ondes, leapfrog.

Exemples d'utilisation :
    python convergence_sem2d.py
    python convergence_sem2d.py --etudes temps --steps 50 100 200 400 800 1600
    python convergence_sem2d.py --etudes h --degres-h 2 3 4

Les resultats (PNG et NPZ) sont ecrits dans ``convergence_sem2D_results/``.

ETUDES (--etudes, par defaut toutes)
-------------------------------------
    temps  ordre EN TEMPS : mode propre de Dirichlet, c constant, degre eleve (erreur spatiale negligeable),
           dt divise par 2 successivement. Attendu : ordre 2 (leapfrog).
    p      convergence en DEGRE a maillage fixe (spectrale : erreur ~ exp(-alpha r)), erreur de temps ELIMINEE.
    h      convergence en TAILLE DE MAILLE h a degre fixe (algebrique : erreur ~ C h^q), erreur de temps ELIMINEE.

SOLUTION FABRIQUEE (etudes p et h) : ELIMINER L'ERREUR DE TEMPS
---------------------------------------------------------------
Domaine [0, L]^2, Dirichlet sur les 4 aretes, c(x, y) = 1 + 0.3 cos(2x) sin(y), a = 2 pi / L, b = 3 pi / L,
phi(x, y) = sin(a x) sin(b y).
Le leapfrog est exact pour toute fonction quadratique en t (la difference centree seconde de t^2 vaut exactement
2 dt^2). On prend donc

    u(x, y, t) = phi(x, y) t^2,   f = ( 2 / c^2 + (a^2 + b^2) t^2 ) phi        ((1/c^2) u_tt - Delta u = f),

avec u = 0 sur les 4 aretes, u(0) = 0, u_t(0) = 0. Seule reste l'erreur de discretisation en
espace : l'ordre mesure est celui de la SEM, quel que soit dt. Le pas est pris sous la CFL (0.9 dt_stable).

ERREURS
-------
    L2  : sqrt(sum_j W_j |U_j - u_j|^2) / sqrt(sum_j W_j |u_j|^2)    (norme L2 discrete, poids GLL)
    max : max_j |U_j - u_j| / max_j |u_j|
(a l'instant final T)

ORDRE OBSERVE
-------------
Entre deux valeurs successives (p_k, e_k) et (p_{k+1}, e_{k+1}) du parametre (h ou dt) :
    q = log(e_k / e_{k+1}) / log(p_k / p_{k+1}).
Ordre "ajuste" : pente log-log sur les derniers points au-dessus du plancher d'arrondi (PLANCHER).
Pour des elements Q_r, l'erreur L2 attendue est en h^{r+1} (au moins) ; l'erreur nodale peut etre meilleure.

LIMITES DU SOLVEUR DU DEPOT (visibles dans les resultats)
---------------------------------------------------------
    * vitesse constante par element : la vitesse lisse c(x, y) de la solution fabriquee est remplacee par sa valeur
      moyenne sur chaque element. Etudes p et h : l'erreur de modele en O(h^2) domine (plateau ~8e-4 en p sur le
      maillage 2 x 2, ordre ~2 en h) ;
    * champs d'onde en float32 : etude temps, l'erreur d'arrondi accumulee (~1e-5 apres quelques milliers de pas)
      masque l'ordre 2 du leapfrog pour les petits dt ;
    * elements carres : etude temps sur (5, 6) elements de 0.2 (au lieu de (2, 2) sur 1.0 x 1.2).
"""

from __future__ import annotations

# =============================================================================
# PARAMETRES A MODIFIER (les options de la ligne de commande les surchargent)
# =============================================================================
SORTIE = "convergence_sem2D_results"
PLANCHER = 1e-11                   # erreur consideree comme "plancher d'arrondi" (ignoree dans l'ajustement)

# --- solution fabriquee (etudes p et h)
LONGUEUR = 1.0                     # cote L du domaine carre
DEGRES_P = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)   # etude p : degres testes
ELEMENTS_P = 2                     # etude p : maillage fixe ELEMENTS_P x ELEMENTS_P
DEGRES_H = (1, 2, 3, 4)            # etude h : degres testes
ELEMENTS_H = (2, 4, 8, 16, 32)     # etude h : maillages n x n (h = L / n)
MAX_DDL = 20000                    # etude h : on saute les maillages de plus de MAX_DDL ddl (cout)

T_FINAL = 1.0                      # instant final (etudes p et h)
SECURITE_CFL = 0.9                 # dt = T / ceil(T / (SECURITE_CFL * dt_stable)) pour les etudes p et h
LX_T, LY_T, C_T = 1.0, 1.2, 1.5    # etude temps : domaine et vitesse (mode sin(pi x / lx) sin(2 pi y / ly))
ELEMENTS_T, DEGRE_T = (5, 6), 10   # etude temps : maillage (elements carres de 0.2) et degre (spatialement quasi exact)
T_T = 1.0                          # etude temps : instant final
STEPS_T = (400, 800, 1600, 3200)            # etude temps : nombres de pas (dt = T / steps ; 200 depasse la CFL)
# =============================================================================

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from sem2d_depot import FACES, CartesianQuadMesh, SEM2DSolver

ETUDES = ("temps", "p", "h")


# =============================================================================
# OUTILS COMMUNS
# =============================================================================
def speed_function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vitesse variable lisse, strictement positive : c in [0.7, 1.3]."""
    return 1.0 + 0.3 * np.cos(2.0 * x) * np.sin(y)


def errors(U: np.ndarray, ref: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(erreur L2 relative discrete, erreur max relative) entre U et la solution de reference aux noeuds."""
    d = np.abs(U - ref)
    return float(np.sqrt(np.sum(w * d ** 2) / np.sum(w * np.abs(ref) ** 2))), float(d.max() / np.abs(ref).max())


def observed_orders(p: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Ordres entre valeurs successives du parametre : q_k = log(e_k / e_{k+1}) / log(p_k / p_{k+1})."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(e[:-1] / e[1:]) / np.log(p[:-1] / p[1:])


def fitted_order(p: np.ndarray, e: np.ndarray, floor: float, last: int = 3) -> float:
    """Pente log-log sur les `last` derniers points dont l'erreur depasse le plancher d'arrondi (nan si < 2 points)."""
    ok = np.flatnonzero(e > floor)[-last:]
    if ok.size < 2:
        return float("nan")
    return float(np.polyfit(np.log(p[ok]), np.log(e[ok]), 1)[0])


def last_state(generator):
    """Dernier element d'un generateur (sans garder tous les etats en memoire)."""
    last = None
    for last in generator:
        pass
    return last


def print_degree_table(res: dict, title: str, extra: str = "") -> None:
    """Tableau erreur vs degre (etude p) et pente exponentielle de log(erreur) en fonction de r."""
    print(f"\n=== {title} ===")
    steps = "steps" in res
    print("  degre |   ddl  |" + (" pas |" if steps else "") + "  erreur L2  | erreur max  | facteur L2 (e_r / e_{r+1})")
    e = res["l2"]
    for i, r in enumerate(res["degree"]):
        fac = f"{e[i] / e[i + 1]:9.1f}" if i + 1 < e.size and e[i + 1] > 0 else "        -"
        ndof = f"{res['ndof'][i]:6d}" if "ndof" in res else "     -"
        st = f" {res['steps'][i]:4d} |" if steps else ""
        print(f"   {r:3d}  | {ndof} |{st} {e[i]:10.3e}  | {res['max'][i]:10.3e}  | {fac}")
    ok = np.flatnonzero(e > PLANCHER)
    if ok.size >= 3:
        slope = np.polyfit(res["degree"][ok], np.log(e[ok]), 1)[0]
        print(f"  Decroissance exponentielle : e ~ exp({slope:.2f} r) (pente de log e en fonction de r, points > plancher)")
    if extra:
        print(extra)


def print_h_tables(res: dict, title: str) -> None:
    """Tableaux erreur vs h pour chaque degre, avec ordres observes et ordre ajuste."""
    print(f"\n=== {title} ===")
    for r, d in res.items():
        q, qm = observed_orders(d["h"], d["l2"]), observed_orders(d["h"], d["max"])
        steps = "steps" in d
        print(f"\n  degre r = {r}  (ordre L2 theorique >= {r + 1})")
        print("     n |      h     |   ddl  |" + (" pas |" if steps else "")
              + "  erreur L2  | ordre L2 | erreur max  | ordre max")
        for i, n in enumerate(d["n"]):
            o2 = f"{q[i - 1]:7.2f}" if i > 0 else "      -"
            om = f"{qm[i - 1]:7.2f}" if i > 0 else "      -"
            st = f" {d['steps'][i]:4d} |" if steps else ""
            print(f"   {n:4d}  | {d['h'][i]:10.5f} | {d['ndof'][i]:6d} |{st} {d['l2'][i]:10.3e}  |  {o2}  |"
                  f" {d['max'][i]:10.3e}  |  {om}")
        print(f"     ordre ajuste (derniers points > plancher) : L2 = {fitted_order(d['h'], d['l2'], PLANCHER):.2f}"
              f", max = {fitted_order(d['h'], d['max'], PLANCHER):.2f}")
    print("\n  Remarque : les ordres ne sont significatifs que dans le regime asymptotique (dernieres lignes) ;"
          " les maillages tres grossiers\n  (peu de points par longueur d'onde) peuvent donner une erreur non monotone.")


def collect_arrays(res: dict) -> dict:
    """Aplatit les resultats pour np.savez : cles '<etude>_<nom>' et 'h_r<degre>_<nom>'."""
    arrays: dict = {}
    for key, val in res.items():
        if key == "h":
            for r, d in val.items():
                for k, v in d.items():
                    arrays[f"h_r{r}_{k}"] = v
        else:
            for k, v in val.items():
                arrays[f"{key}_{k}"] = v
    return arrays


def plot_panel(ax, key: str, res: dict) -> None:
    """Un panneau de la figure : temps (loglog + pente 2), p (semilog en r) ou h (loglog + pentes r + 1)."""
    if key == "temps":
        d = res["temps"]
        ax.loglog(d["dt"], np.maximum(d["l2"], 1e-16), "o-", label="erreur L2")
        ax.loglog(d["dt"], np.maximum(d["max"], 1e-16), "s--", label="erreur max")
        ax.loglog(d["dt"], d["l2"][-1] * (d["dt"] / d["dt"][-1]) ** 2, "k:", label="pente 2")
        ax.set(xlabel="dt", ylabel="erreur relative", title="Ordre en temps (leapfrog)")
        ax.legend()
    elif key == "p":
        d = res[key]
        ax.semilogy(d["degree"], np.maximum(d["l2"], 1e-16), "o-", label="erreur L2")
        ax.semilogy(d["degree"], np.maximum(d["max"], 1e-16), "s--", label="erreur max")
        ax.set(xlabel="degre r", ylabel="erreur relative", title="Convergence en degre (solution fabriquee)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    else:
        for r, d in res["h"].items():
            line, = ax.loglog(d["h"], np.maximum(d["l2"], 1e-16), "o-", label=f"r = {r}")
            ax.loglog(d["h"], d["l2"][-1] * (d["h"] / d["h"][-1]) ** (r + 1), ":", color=line.get_color(), lw=1)   # ancree au maillage le plus fin
        ax.set(xlabel="h", ylabel="erreur L2 relative", title="Convergence en h (pointilles : pente theorique r + 1)")
        ax.set_ylim(bottom=1e-14)
        ax.legend()
    ax.grid(alpha=0.3, which="both")


def make_figure(path: Path, res: dict, suptitle: str) -> None:
    panels = [k for k in ETUDES if k in res]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 5.4), constrained_layout=True, squeeze=False)
    for ax, key in zip(axes[0], panels):
        plot_panel(ax, key, res)
    fig.suptitle(suptitle)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# EQUATION DES ONDES
# =============================================================================
def wave_study_time(steps_list, lx: float, ly: float, c: float, elements, degree: int, T: float) -> dict:
    """Mode propre u = cos(w t) sin(pi x / lx) sin(2 pi y / ly), w = c pi sqrt(1/lx^2 + 4/ly^2)."""
    mesh = CartesianQuadMesh(tuple(elements), degree, (lx, ly))
    solver = SEM2DSolver(mesh, c, dirichlet_faces=FACES)
    x, y = mesh.coordinates.T
    mode = np.sin(np.pi * x / lx) * np.sin(2.0 * np.pi * y / ly)
    omega = c * np.pi * np.sqrt(1.0 / lx ** 2 + 4.0 / ly ** 2)
    dt_max = solver.stable_dt(1.0)
    dts, l2, mx, used = [], [], [], []
    for steps in steps_list:
        dt = T / steps
        if dt > dt_max:                                          # au-dela de la CFL le schema explose
            print(f"  (steps = {steps} ignore : dt = {dt:.2e} > dt_stable = {dt_max:.2e})")
            continue
        u = last_state(solver.simulate(mode, dt, steps))
        e_l2, e_mx = errors(u, np.cos(omega * T) * mode, solver.ops.W)
        dts.append(dt); l2.append(e_l2); mx.append(e_mx); used.append(steps)
    return dict(steps=np.array(used), dt=np.array(dts), l2=np.array(l2), max=np.array(mx), dt_stable=np.array(dt_max))


def wave_mms_error(degree: int, n: int, length: float, T: float, safety: float) -> tuple[float, float, int, int]:
    """Erreur (L2, max, ddl, pas de temps) pour u = phi(x, y) t^2, maillage n x n, degre `degree`."""
    a, b = 2.0 * np.pi / length, 3.0 * np.pi / length
    phi = lambda x, y: np.sin(a * x) * np.sin(b * y)
    mesh = CartesianQuadMesh((n, n), degree, (length, length))
    x, y = mesh.coordinates.T
    solver = SEM2DSolver(mesh, speed_function(x, y), dirichlet_faces=FACES)
    steps = int(np.ceil(T / (safety * solver.stable_dt(1.0))))   # dt = T / steps <= safety * dt_stable
    dt = T / steps
    source = lambda xx, yy, t: (2.0 / speed_function(xx, yy) ** 2 + (a ** 2 + b ** 2) * t ** 2) * phi(xx, yy)
    u = last_state(solver.simulate(np.zeros(mesh.ndof), dt, steps, source=source))
    l2, mx = errors(u, T ** 2 * phi(x, y), solver.ops.W)
    return l2, mx, mesh.ndof, steps


def wave_study_p(degrees, n: int, length: float, T: float, safety: float) -> dict:
    rows = [wave_mms_error(r, n, length, T, safety) for r in degrees]
    return dict(degree=np.array(degrees), l2=np.array([r[0] for r in rows]), max=np.array([r[1] for r in rows]),
                ndof=np.array([r[2] for r in rows]), steps=np.array([r[3] for r in rows]))


def wave_study_h(degrees, ns, length: float, T: float, safety: float, max_ddl: int) -> dict:
    out = {}
    for r in degrees:
        # On saute les maillages minuscules (moins de 9 ddl libres) : l'estimation de dt_stable par Lanczos
        # (SEM2DSolver.stable_dt, eigsh avec k = 1) n'a pas de sens pour un systeme de taille 1.
        used = [n for n in ns if (n * r - 1) ** 2 >= 9 and (n * r + 1) ** 2 <= max_ddl]
        rows = [wave_mms_error(r, n, length, T, safety) for n in used]
        out[r] = dict(n=np.array(used), h=length / np.array(used, dtype=float),
                      l2=np.array([q[0] for q in rows]), max=np.array([q[1] for q in rows]),
                      ndof=np.array([q[2] for q in rows]), steps=np.array([q[3] for q in rows]))
    return out


def print_time_table(res: dict) -> None:
    print("\n=== ONDES - etude temps : ordre du leapfrog (mode propre de Dirichlet, c constant) ===")
    q, qm = observed_orders(res["dt"], res["l2"]), observed_orders(res["dt"], res["max"])
    print(f"  dt_stable = {float(res['dt_stable']):.3e}")
    print("   pas |      dt     |  erreur L2  | ordre L2 | erreur max  | ordre max")
    for i, s in enumerate(res["steps"]):
        o2 = f"{q[i - 1]:7.2f}" if i > 0 else "      -"
        om = f"{qm[i - 1]:7.2f}" if i > 0 else "      -"
        print(f"  {s:5d} | {res['dt'][i]:10.3e}  | {res['l2'][i]:10.3e}  |  {o2}  | {res['max'][i]:10.3e}  |  {om}")
    print(f"  ordre ajuste : L2 = {fitted_order(res['dt'], res['l2'], PLANCHER):.2f}, "
          f"max = {fitted_order(res['dt'], res['max'], PLANCHER):.2f}   (attendu : 2)")


def run_wave(a: argparse.Namespace, etudes) -> dict:
    res: dict = {}
    if "temps" in etudes:
        res["temps"] = wave_study_time(a.steps, LX_T, LY_T, C_T, ELEMENTS_T, a.degre_t, T_T)
        print_time_table(res["temps"])
    if "p" in etudes:
        res["p"] = wave_study_p(a.degres_p, a.elements_p, a.longueur, a.t_final, a.securite_cfl)
        print_degree_table(res["p"], f"ONDES - etude p : convergence en degre, erreur de temps nulle "
                                     f"(maillage {a.elements_p} x {a.elements_p})")
    if "h" in etudes:
        res["h"] = wave_study_h(a.degres_h, a.elements_h, a.longueur, a.t_final, a.securite_cfl, a.max_ddl)
        print_h_tables(res["h"], "ONDES - etude h : convergence en taille de maille, erreur de temps nulle")
    return res


# =============================================================================
# PROGRAMME PRINCIPAL
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--etudes", nargs="+", choices=ETUDES, default=list(ETUDES),
                   help="etudes a faire (defaut : temps p h)")
    p.add_argument("--longueur", type=float, default=LONGUEUR)
    p.add_argument("--degres-p", type=int, nargs="+", default=list(DEGRES_P))
    p.add_argument("--elements-p", type=int, default=ELEMENTS_P)
    p.add_argument("--degres-h", type=int, nargs="+", default=list(DEGRES_H))
    p.add_argument("--elements-h", type=int, nargs="+", default=list(ELEMENTS_H))
    p.add_argument("--max-ddl", type=int, default=MAX_DDL)
    p.add_argument("--t-final", type=float, default=T_FINAL, help="instant final (etudes p et h)")
    p.add_argument("--securite-cfl", type=float, default=SECURITE_CFL, help="dt = T / ceil(T / (securite dt_stable))")
    p.add_argument("--steps", type=int, nargs="+", default=list(STEPS_T), help="nombres de pas (etude temps)")
    p.add_argument("--degre-t", type=int, default=DEGRE_T, help="degre spatial de l'etude temps")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / SORTIE,
                   help="dossier des resultats (defaut : a cote du script)")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = run_wave(a, a.etudes)
    make_figure(a.output / "convergence_wave_equation.png", res, "Convergence du solveur SEM equation des ondes 2D")
    np.savez_compressed(a.output / "convergence_wave_equation.npz", **collect_arrays(res))
    print(f"\nTemps total : {time.perf_counter() - t0:.1f} s")
    print(f"Figures et donnees : {a.output.resolve()}")


if __name__ == "__main__":
    main()
