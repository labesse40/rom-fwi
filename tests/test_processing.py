import numpy as np

from utilities2D.processing.filter import frequency_filter, suavxy_f
from utilities2D.processing.interpolate import linear_interpolation, resample_w_interp


class TestFrequencyFilter:
    def test_fmax_all_returns_signal(self):
        signal = np.random.rand(101, 2)
        out = frequency_filter(signal, "all", 0.01)
        assert out is signal

    def test_lowpass_removes_high_frequency(self):
        dt = 0.002
        t = np.arange(501) * dt
        f_low, f_high = 5.0, 40.0
        signal = np.sin(2 * np.pi * f_low * t) + 0.5 * np.sin(2 * np.pi * f_high * t)
        signal = signal.reshape(-1, 1)

        filtered = frequency_filter(signal, fmax=10., dt=dt)

        def amplitude(data, freq):
            spec = np.abs(np.fft.rfft(data[:, 0]))
            freqs = np.fft.rfftfreq(data.shape[0], dt)
            return spec[np.argmin(np.abs(freqs - freq))]

        # High frequency is strongly attenuated, low frequency is preserved
        assert amplitude(filtered, f_high) < 0.05 * amplitude(signal, f_high)
        assert amplitude(filtered, f_low) > 0.8 * amplitude(signal, f_low)

    def test_output_shape_matches_input(self):
        signal = np.random.rand(201, 3)
        filtered = frequency_filter(signal, fmax=15., dt=0.004)
        assert filtered.shape == signal.shape


class TestSuavxyF:
    def test_constant_matrix_is_invariant(self):
        m = np.full((10, 10), 5.0)
        smoothed = suavxy_f(m, 1, 1)
        assert smoothed.shape == m.shape
        assert np.allclose(smoothed, 5.0)

    def test_smooths_extreme_value(self):
        m = np.zeros((11, 11))
        m[5, 5] = 100.0  # single spike
        smoothed = suavxy_f(m, 2, 2)
        assert smoothed[5, 5] < 100.0  # spike is averaged with neighbors
        assert np.isclose(smoothed.sum(), m.sum())  # rough conservation of the mean scale


class TestLinearInterpolation:
    def test_already_sampled_returns_unchanged(self):
        tmax, dt_new = 1.0, 0.01
        data = np.sin(2 * np.pi * 5 * np.arange(int(tmax / dt_new) + 1) * dt_new).reshape(-1, 1)
        out = linear_interpolation(data, tmax, dt_new, dt_new)
        assert out is data

    def test_downsampling_by_two(self):
        tmax, dt, dt_new = 1.0, 0.005, 0.01
        n = int(tmax / dt) + 1
        data = np.sin(2 * np.pi * 5 * np.arange(n) * dt).reshape(-1, 1)
        out = linear_interpolation(data, tmax, dt, dt_new)

        expected_n = int(tmax / dt_new) + 1
        assert out.shape[0] == expected_n

        t_new = np.arange(out.shape[0]) * dt_new
        reference = np.sin(2 * np.pi * 5 * t_new)
        assert np.max(np.abs(out[:, 0] - reference)) < 0.05

    def test_upsampling_by_two(self):
        tmax, dt, dt_new = 1.0, 0.01, 0.005
        n = int(tmax / dt) + 1
        data = np.sin(2 * np.pi * 5 * np.arange(n) * dt).reshape(-1, 1)
        out = linear_interpolation(data, tmax, dt, dt_new)

        assert out.shape[0] == 2 * n  # resample_poly does not trim

        # Even-index samples must reproduce the original data points
        assert np.max(np.abs(out[::2, 0] - data[:, 0])) < 1e-2

    def test_inconsistent_dt_is_adjusted(self):
        # data does not match (tmax, dt); dt must be recomputed from the data size
        tmax, dt, dt_new = 1.0, 0.01, 0.005
        data = np.random.rand(151).reshape(-1, 1)
        out = linear_interpolation(data, tmax, dt, dt_new)
        assert out.shape[0] == 202  # dt adjusted to 1/150, ratio 4/3


class TestResampleWInterp:
    def test_upscale_shape_and_corners(self):
        data = np.arange(100, dtype=float).reshape(10, 10)
        out = resample_w_interp(data, 2)
        assert out.shape == (20, 20)
        assert np.isclose(out[0, 0], 0.0)
        assert np.isclose(out[-1, -1], 99.0)

    def test_constant_field_is_invariant(self):
        data = np.full((8, 8), 3.0)
        out = resample_w_interp(data, 1.5)
        assert np.allclose(out, 3.0)


def test_observed_data_cache_returns_same_residual(tmp_path, monkeypatch):
    import segyio
    from utilities2D.fwi import misfit as cf
    path = str(tmp_path / "obs.sgy")
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 50)).astype(np.float32)
    spec = segyio.spec(); spec.format = 5; spec.samples = list(range(50)); spec.tracecount = 4
    with segyio.create(path, spec) as f:
        for i in range(4):
            f.trace[i] = data[i]
    cf._OBS_CACHE.clear()
    sim = rng.standard_normal((50, 4))
    double = lambda d, k: 2.0 * d
    r1 = cf.ObservedData(path, filtering=[double, 1], cache=True).residual(sim)
    reads = []
    orig = cf.segyio.open
    monkeypatch.setattr(cf.segyio, "open", lambda *a, **k: reads.append(1) or orig(*a, **k))
    r2 = cf.ObservedData(path, filtering=[double, 1], cache=True).residual(sim)
    r3 = cf.ObservedData(path, filtering=[double, 1]).residual(sim)
    assert reads == [1]  # cached instance did not reread, uncached one did
    assert np.array_equal(r1, r2) and np.array_equal(r1, r3)
    assert np.allclose(r1, 2.0 * data.T - sim)
    cf._OBS_CACHE.clear()


def test_diagonal_or_none():
    import scipy.sparse as sp
    from utilities2D.solvers.acoustic import diagonal_or_none
    D = sp.diags([1.0, 2.0, 3.0], format="csr")
    assert np.array_equal(diagonal_or_none(D), [1.0, 2.0, 3.0])
    assert diagonal_or_none(D + sp.csr_matrix(([1e-30], ([0], [2])), shape=(3, 3))) is None
