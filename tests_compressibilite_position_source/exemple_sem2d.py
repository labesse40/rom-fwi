"""Exemple 2D SEM : equation des ondes acoustiques (leapfrog), solveur du depot (utilities2D, via sem2d_depot.py).

Exemples d'utilisation :
    python exemple_sem2d.py
    python exemple_sem2d.py --model gradient_vertical --f0 12
    python exemple_sem2d.py --model gaussian --t-max 1.5

Les resultats (PNG, GIF et donnees NPZ) sont ecrits dans ``sem2d_results/``.
Matplotlib et Pillow sont necessaires pour les visualisations et animations.

Le solveur du depot impose des elements carres (24 x 40 elements de 25 m par defaut sur 600 x 1000 m) et une
vitesse constante par element (le modele est evalue au centre de chaque element).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from sem2d_depot import (VELOCITY_MODEL_TYPES, CartesianQuadMesh, SEM2DSolver, ricker,
                                 velocity_field)


FACES = ("x_min", "x_max", "y_min", "y_max")
TOP_DIRICHLET = ("y_min",)  # y=0, surface superieure (Y augmente vers la profondeur)


def _grid_view(mesh: CartesianQuadMesh, field: np.ndarray) -> np.ndarray:
    """Convertit le vecteur SEM (x rapide) en image [y, x]."""
    nx, ny = mesh.shape
    return np.asarray(field).reshape(ny, nx)


def _extent(mesh: CartesianQuadMesh) -> tuple[float, float, float, float]:
    return (0.0, mesh.lengths[0], mesh.lengths[1], 0.0)


def _save_velocity_plot(mesh: CartesianQuadMesh, speed: np.ndarray, output: Path,
                        title: str) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    image = axis.imshow(_grid_view(mesh, speed), extent=_extent(mesh), origin="upper",
                        aspect="auto", cmap="viridis")
    figure.colorbar(image, ax=axis, label="Vitesse c (m/s)")
    axis.set(xlabel="x (m)", ylabel="Profondeur y (m)", title=title)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def _save_wave_animation(mesh: CartesianQuadMesh, snapshots: np.ndarray, times: np.ndarray,
                         output: Path, log_scale: bool = False) -> None:
    amplitude = max(float(np.max(np.abs(snapshots))), 1.0e-15)
    if log_scale:
        initial = np.log10(np.abs(_grid_view(mesh, snapshots[0])) / amplitude + 1.0e-6)
        cmap, vmin, vmax = "magma", -6.0, 0.0
        colorbar_label = "log10(|u| / |u|max)"
    else:
        initial = _grid_view(mesh, snapshots[0])
        cmap, vmin, vmax = "seismic", -amplitude, amplitude
        colorbar_label = "Amplitude u"

    figure, axis = plt.subplots(figsize=(9, 5))
    image = axis.imshow(initial, extent=_extent(mesh), origin="upper", aspect="auto",
                        cmap=cmap, vmin=vmin, vmax=vmax, animated=True)
    figure.colorbar(image, ax=axis, label=colorbar_label)
    axis.set(xlabel="x (m)", ylabel="Profondeur y (m)")
    title = axis.set_title("")

    def update(frame: int):
        field = _grid_view(mesh, snapshots[frame])
        if log_scale:
            field = np.log10(np.abs(field) / amplitude + 1.0e-6)
        image.set_data(field)
        title.set_text(f"Equation des ondes - t = {times[frame]:.4f} s")
        return image, title

    movie = FuncAnimation(figure, update, frames=len(times), interval=80, blit=True)
    movie.save(output, writer="pillow", fps=12)
    plt.close(figure)


def run_wave_example(mesh: CartesianQuadMesh, model_type: str, c_base: float,
                     f0: float, delay: float, t_max: float, requested_dt: float | None,
                     safety: float, snapshot_interval: int, source_xy: tuple[float, float],
                     source_width: float, output_dir: Path) -> None:
    Lx, Ly = mesh.lengths
    speed_function = lambda x, y: velocity_field(model_type, x, y, c_base, Lx, Ly)
    solver = SEM2DSolver(mesh, wave_speed=speed_function, abc_faces=FACES,
                         dirichlet_faces=TOP_DIRICHLET)
    if not 0.0 < safety < 1.0:
        raise ValueError("safety doit etre strictement compris entre 0 et 1")
    dt_limit = solver.stable_dt(safety=safety)
    dt = dt_limit if requested_dt is None else min(float(requested_dt), dt_limit)
    if dt <= 0 or t_max <= 0:
        raise ValueError("dt et t_max doivent etre strictement positifs")
    if requested_dt is not None and requested_dt > dt_limit:
        print(f"dt demande ({requested_dt:.4e} s) > limite estimee ({dt_limit:.4e} s); "
              f"dt ramene a {dt_limit:.4e} s")

    # Arrondir le nombre de pas vers le haut puis recalculer dt assure t_final=t_max.
    steps = max(1, int(np.ceil(t_max / dt)))
    dt = t_max / steps
    x0, y0 = source_xy
    sigma = source_width
    if sigma <= 0:
        raise ValueError("source_width doit etre strictement positif")

    def source(x, y, time):
        spatial = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2.0 * sigma**2))
        return spatial * ricker(time, f0=f0, t0=delay)

    snapshots = [np.zeros(mesh.ndof, dtype=float)]
    times = [0.0]

    def record(step: int, time: float, state: np.ndarray) -> None:
        if step % snapshot_interval == 0 or step == steps:
            snapshots.append(state.copy())
            times.append(time)
        if step % max(1, steps // 5) == 0:
            print(f"  Onde : {100 * step // steps:3d}% (t={time:.4f} s)")

    initial = np.zeros(mesh.ndof, dtype=float)
    for _ in solver.simulate(initial, dt=dt, steps=steps, source=source, callback=record):
        pass
    snapshots_array, times_array = np.asarray(snapshots), np.asarray(times)
    speed = solver.c
    hx, hy = mesh.h
    points_per_wavelength = (float(speed.min()) / (2.5 * f0)
                             / (min(hx, hy) / mesh.degree))
    print(f"Resolution spatiale approx. : {points_per_wavelength:.1f} noeuds par longueur "
          f"d'onde minimale (estimation a 2.5*f0)")
    if points_per_wavelength < 5.0:
        print("  Attention : resolution faible; augmentez le degre ou le nombre "
              "d'elements, ou reduisez f0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_velocity_plot(mesh, speed, output_dir / "vitesse_modele.png",
                        f"Modele de vitesse : {model_type}")
    for log_scale, suffix in ((False, "lineaire"), (True, "log")):
        _save_wave_animation(mesh, snapshots_array, times_array,
                             output_dir / f"onde_{suffix}.gif", log_scale)
    np.savez_compressed(output_dir / "onde_snapshots.npz", snapshots=snapshots_array,
                        times=times_array, speed=speed, coordinates=mesh.coordinates,
                        mesh_shape=np.asarray(mesh.shape), lengths=np.asarray(mesh.lengths),
                        dt=dt, source_frequency=f0, source_delay=delay,
                        source_xy=np.asarray(source_xy), source_width=sigma)
    print(f"Onde : dt={dt:.4e} s, {steps} pas, {len(times)} snapshots")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VELOCITY_MODEL_TYPES, default="gradient_vertical",
                        help="Modele de vitesse heterogene")
    parser.add_argument("--lengths", type=float, nargs=2, metavar=("LX", "LY"),
                        default=(600.0, 1000.0), help="Dimensions du domaine en metres")
    parser.add_argument("--elements", type=int, nargs=2, metavar=("NX", "NY"),
                        default=(24, 40), help="Nombre d'elements SEM selon x et y (elements carres)")
    parser.add_argument("--degree", type=int, default=4, help="Degre polynomial SEM")
    parser.add_argument("--c-base", type=float, default=1500.0,
                        help="Vitesse de reference en m/s")
    parser.add_argument("--f0", type=float, default=15.0,
                        help="Frequence centrale de l'ondelette de Ricker (Hz)")
    parser.add_argument("--delay", type=float, default=None,
                        help="Retard de Ricker en secondes (defaut : 1.2/f0)")
    parser.add_argument("--t-max", type=float, default=2.5,
                        help="Duree de simulation de l'equation des ondes (s)")
    parser.add_argument("--dt", type=float, default=None,
                        help="Pas de temps souhaite; par defaut, limite stable estimee")
    parser.add_argument("--cfl-safety", type=float, default=0.8,
                        help="Marge appliquee a la limite stable du solveur (0 < valeur < 1)")
    parser.add_argument("--snapshot-every", type=int, default=4,
                        help="Enregistrer un snapshot tous les N pas")
    parser.add_argument("--source-xy", type=float, nargs=2, metavar=("X", "Y"), default=None,
                        help="Position de la source en metres (defaut : centre du domaine)")
    parser.add_argument("--source-width", type=float, default=None,
                        help="Ecart-type spatial de la source (defaut : min(Lx,Ly)/30)")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "sem2d_results",
                        help="Dossier des figures, animations et fichiers NPZ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.degree < 1 or min(args.elements) < 1:
        raise ValueError("degree et elements doivent etre positifs")
    if args.f0 <= 0:
        raise ValueError("f0 doit etre strictement positif")
    if args.snapshot_every < 1:
        raise ValueError("snapshot-every doit etre au moins 1")
    Lx, Ly = args.lengths
    delay = 1.2 / args.f0 if args.delay is None else args.delay
    source_xy = (Lx / 2.0, Ly / 2.0) if args.source_xy is None else tuple(args.source_xy)
    source_width = min(Lx, Ly) / 30.0 if args.source_width is None else args.source_width
    mesh = CartesianQuadMesh(tuple(args.elements), args.degree, tuple(args.lengths))
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Maillage SEM : {mesh.shape[0]} x {mesh.shape[1]} ddl, "
          f"{args.elements[0]} x {args.elements[1]} elements, degre {args.degree}")
    print(f"Modele : {args.model}; source : {source_xy}, largeur={source_width:g} m")
    run_wave_example(mesh, args.model, args.c_base, args.f0, delay, args.t_max,
                     args.dt, args.cfl_safety, args.snapshot_every, source_xy,
                     source_width, args.output)
    print(f"Resultats enregistres dans : {args.output.resolve()}")


if __name__ == "__main__":
    main()
