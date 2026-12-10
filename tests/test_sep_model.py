
import numpy as np
import pytest

from utilities2D.io.sep import SEPModel, SEPHeader


@pytest.fixture
def header_dict():
    return {
        "n1": 4, "n2": 5, "n3": 6,
        "o1": 100., "o2": 200., "o3": 300.,
        "d1": 10., "d2": 20., "d3": 30.,
        "label1": "x", "label2": "y", "label3": "z",
        "head": "model.H",
        "in": "model.H@",
        "data_format": "native_float",
        "esize": 4,
        "data_type": "points",
    }


@pytest.fixture
def model(header_dict):
    # SEP layout: fastest axis first (n1), numpy shape is reversed (n3, n2, n1)
    data = np.random.rand(6, 5, 4)
    return SEPModel(header_dict, data)


class TestSEPHeader:
    def test_header_attributes(self, header_dict):
        h = SEPHeader(header_dict)
        assert h.get_number_of_elements() == (4, 5, 6)
        assert h.get_step_sizes() == (10., 20., 30.)
        assert h.get_origin() == (100., 200., 300.)
        assert h.get_labels() == ("x", "y", "z")

    def test_bounds_points(self, header_dict):
        h = SEPHeader(header_dict)
        bmin, bmax = h.get_bounds()
        assert bmin == (100., 200., 300.)
        assert bmax == (100. + 4 * 10., 200. + 5 * 20., 300. + 6 * 30.)

    def test_bounds_cells(self, header_dict):
        header_dict["data_type"] = "cells"
        h = SEPHeader(header_dict)
        bmin, bmax = h.get_bounds()
        assert bmax == (100. + 3 * 10., 200. + 4 * 20., 300. + 5 * 30.)

    def test_setters(self, header_dict):
        h = SEPHeader(header_dict)
        h.set_number_of_elements((7, 8, 9))
        h.set_origin((0., 0., 0.))
        assert h.get_number_of_elements() == (7, 8, 9)
        assert h.get_origin() == (0., 0., 0.)


class TestSEPModel:
    def test_model_attributes(self, model):
        assert model.get_number_of_elements() == (4, 5, 6)
        assert model.get_step_sizes() == (10., 20., 30.)
        assert model.get_global_origin() == (100., 200., 300.)
        assert model.get_bounds() == ((100., 200., 300.),
                                     (100. + 4 * 10., 200. + 5 * 20., 300. + 6 * 30.))

    def test_get_model_points(self, model):
        data = model.get_model(datatype="points")
        assert data.shape == (6, 5, 4)
        assert model.bin.datatype == "points"

    def test_min_max(self, model):
        data = model.bin.data
        assert model.get_min_value() == pytest.approx(data.min())
        assert model.get_max_value() == pytest.approx(data.max())
        mn, mx = model.get_min_and_max_values()
        assert (mn, mx) == (pytest.approx(data.min()), pytest.approx(data.max()))

    def test_export_and_read_back(self, model, tmp_path):
        model.export(directory=str(tmp_path))

        headfile = tmp_path / "model.H"
        binfile = tmp_path / "model.H@"
        assert headfile.exists()
        assert binfile.exists()

        # Re-read the exported model and compare the data
        reloaded = SEPModel(header=str(headfile))
        data = model.get_model(datatype="points")
        rdata = reloaded.get_model(datatype="points")
        assert rdata.shape == (6, 5, 4)
        assert np.allclose(rdata, data, atol=1e-6)

    def test_export_to_subdirectory(self, model, tmp_path):
        subdir = tmp_path / "out"
        subdir.mkdir()
        model.export(directory=str(subdir))
        assert (subdir / "model.H").exists()
        assert (subdir / "model.H@").exists()

    def test_copy(self, model):
        c = model.copy(header="copy.H")
        assert c.header.head == "copy.H"
        assert c.header.bin == "copy.H@"
        assert np.array_equal(c.bin.data, model.bin.data)

    def test_getslice(self, model):
        data = model.get_model(datatype="points")
        slice_x = model.get_slice(axis="x", index=0)
        assert slice_x.shape == (5, 4)
        assert np.allclose(slice_x, data[0, :, :])
        slice_y = model.get_slice(axis="y", index=2)
        assert np.allclose(slice_y, data[:, 2, :])
        slice_z = model.get_slice(axis="z", index=1)
        assert np.allclose(slice_z, data[:, :, 1])
        with pytest.raises(AssertionError):
            model.get_slice(axis="t")
