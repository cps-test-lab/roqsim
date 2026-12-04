"""The sketch window stamps what it returns, and refuses to seed from a sketch it cannot read.

Seeding from a newer sketch would drop the keys the window does not know and send back a sketch in
this version, silently losing what the newer one said.
"""

from __future__ import annotations

import pytest
from roqsim_scene_builder.floorplan_window import SketchModel, load_sketch, write_result

from roqsim.floorplan_geometry import SKETCH_VERSION


def test_the_result_is_stamped():
    # nothing version 2 added: version 1, which a roqsim that predates version 2 still reads
    assert write_result(None, "", SketchModel())["version"] == 1


def test_a_result_with_a_thickness_is_stamped_version_2():
    model = SketchModel()
    model.add_line(0, 0, 4, 0, thickness_m=0.3)
    assert write_result(None, "", model)["version"] == SKETCH_VERSION == 2


def test_a_newer_seed_is_refused():
    with pytest.raises(ValueError, match=rf"version {SKETCH_VERSION + 1}"):
        load_sketch({"version": SKETCH_VERSION + 1, "lines": []})


def test_an_unstamped_seed_loads():
    model, _ = load_sketch({"lines": [{"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 1, "y1_m": 0}]})
    assert len(model.lines) == 1
