"""True and starting velocity models of the example: a vertical gradient
background with a Gaussian high-velocity anomaly (true model) and the
background alone (starting model), on 100 x 50 cells of 10 m."""
import h5py
import numpy as np

NX, NZ, H = 100, 50, 10.0

x = (np.arange(NX) + 0.5) * H
z = (np.arange(NZ) + 0.5) * H
X, Z = np.meshgrid(x, z)            # shape (NZ, NX), z downwards
background = 1800.0 + 1.2 * Z
anomaly = 400.0 * np.exp(-((X - 500.0)**2 + (Z - 300.0)**2) / (2 * 60.0**2))

for name, v in (("vp_true.hdf5", background + anomaly), ("vp_start.hdf5", background)):
    with h5py.File(name, "w") as f:
        f.create_dataset("velocity", data=v)
    print(f"{name}: {v.min():.1f} - {v.max():.1f} m/s")
