"""TOML configuration: merging, path resolution and validation."""
import numpy as np
import pytest

from utilities2D.cli.common import build_acquisition
from utilities2D.io.config import complete_config, load_config

BASE = """
[mesh]
lx = 100.0
ly = 50.0
nx = 10
ny = 5

[time]
t_max = 0.1
dt = 1e-4

[source]
frequency = 10.0

[acquisition]
sources = { start = [10.0, 5.0], end = [90.0, 5.0], count = 3 }
receivers = [[5.0, 2.0], [50.0, 2.0]]
"""


def test_files_are_merged_and_inputs_resolved_from_their_file(tmp_path):
    (tmp_path / "cases").mkdir()
    (tmp_path / "common.toml").write_text(BASE + '\n[data]\ndirectory = "observed"\n')
    (tmp_path / "cases" / "fwi.toml").write_text('[model]\nfile = "vp.h5"\n\n[time]\ndt = 2e-4\n')
    cfg = load_config(tmp_path / "common.toml", tmp_path / "cases" / "fwi.toml")
    assert cfg["time"]["dt"] == 2e-4 and cfg["time"]["t_max"] == 0.1
    assert cfg["model"]["file"] == str(tmp_path / "cases" / "vp.h5")
    assert cfg["data"]["directory"] == str(tmp_path / "observed")
    assert cfg["mesh"]["order"] == 2  # default


@pytest.mark.parametrize("user, message", [
    ({"mesh": {"nxx": 3}}, "Unknown key"),
    ({"meshes": {}}, "Unknown configuration section"),
    ({"mesh": {"lx": 1.0}}, "Missing required"),
])
def test_invalid_configuration_is_rejected(user, message):
    with pytest.raises(ValueError, match=message):
        complete_config(user)


def test_acquisition_lines_and_point_lists(tmp_path):
    (tmp_path / "c.toml").write_text(BASE + '\n[model]\nfile = "vp.h5"\n')
    shots = build_acquisition(load_config(tmp_path / "c.toml")).shots
    assert [s.get_source_coords()[0] for s in shots] == [[10.0, 5.0], [50.0, 5.0], [90.0, 5.0]]
    assert np.allclose(shots[0].get_receiver_coords(), [[5.0, 2.0], [50.0, 2.0]])
    assert [s.id for s in shots] == ["00001", "00002", "00003"]
