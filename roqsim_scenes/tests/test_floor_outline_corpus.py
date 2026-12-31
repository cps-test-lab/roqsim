"""The outline-floor corpus: its random plans keep their bounds, and what the corpus builds stays
built byte for byte -- every file of a ``--floor rect`` build, and the outline floor of every
closed plan.

``data/floor_outline_fingerprints.json`` holds the fingerprints (:func:`record`); a change that
moves one of them changes what an existing plan builds."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path

import _floor_outline_corpus as corpus
import pytest

from roqsim.floorplan_geometry import wall_boxes
from roqsim_scenes.cli import floorplan_to_world as fw

FINGERPRINTS = Path(__file__).resolve().parent / "data" / "floor_outline_fingerprints.json"

#: How many random plans the corpus draws.
RANDOM_COUNT = 200

#: The plans whose whole ``--floor rect`` build is pinned (doors and columns included).
RECT_PLANS = {
    "l_room_with_a_door": {
        "lines": corpus.L_ROOM,
        "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.0}],
    },
    "triangle": {"lines": corpus.CLOSED_PLANS["triangle"]},
    "run_on_corner": {"lines": corpus.RUN_ON["run_on_1.2m"]},
    "box_with_a_column_and_a_fin": {
        "lines": [*corpus.BOX, corpus.line(5, (6, 3), (10, 3))],
        "columns": [{"id": 1, "x_m": 3, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}],
    },
}


def _rect_build(plan, out: Path, **kw) -> dict[str, str]:
    """Every file a build writes, but the textures it copies, as ``{path: sha256}``."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        fw.generate(plan, out / "scene", "s", out / "w" / "s.yaml", {}, 2.5, 0.1, 2.0, **kw)
    return {
        p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.suffix != ".png"
    }


def outline_fingerprint(lines) -> str:
    """The sha256 of the outline floor's rectangles, to the micrometre, as ``generate`` asks for
    them (2.5 m ceiling, 2.0 m openings, 0.1 m default thickness)."""
    bbox = fw.bbox_of(lines, wall_thickness=0.1)
    whole = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    rects = fw.outline_rects(lines, whole, [], bbox, wall_thickness=0.1)
    text = json.dumps([[round(v, 6) for v in r] for r in rects])
    return hashlib.sha256(text.encode()).hexdigest()


def _outline_corpus() -> dict[str, list]:
    plans = dict(corpus.CLOSED_PLANS)
    plans.update({f"random_{k:03d}": p for k, p in enumerate(corpus.random_plans(RANDOM_COUNT))})
    return plans


def record(path: Path = FINGERPRINTS) -> None:
    """Write the fingerprints of what the code at hand builds, only where a change is meant to
    change what an existing plan builds:
    ``python -c "import test_floor_outline_corpus as t; t.record()"`` from this folder."""
    import tempfile

    rect = {}
    for name, plan in RECT_PLANS.items():
        with tempfile.TemporaryDirectory() as tmp:
            rect[name] = _rect_build(plan, Path(tmp))
    outline = {name: outline_fingerprint(lines) for name, lines in _outline_corpus().items()}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"rect": rect, "outline": outline}, indent=1, sort_keys=True) + "\n")


@pytest.fixture(scope="module")
def recorded():
    return json.loads(FINGERPRINTS.read_text())


def test_the_random_plans_keep_their_bounds():
    plans = corpus.random_plans(RANDOM_COUNT)
    t_max = corpus.thickest_wall(corpus.MIN_ANGLE_DEG)
    assert [corpus.check_random_plan(p, t_max) for p in plans] == [""] * RANDOM_COUNT


def test_the_random_plans_are_drawn_the_same_every_time():
    assert corpus.random_plans(20) == corpus.random_plans(20)
    assert corpus.random_plans(20) != corpus.random_plans(20, seed=corpus.SEED + 1)


def test_the_random_plans_reach_their_bounds():
    # the corpus is no gentler than its bounds: sharp corners, thin and thick walls, many corners
    plans = corpus.random_plans(RANDOM_COUNT)
    angles = [min(corpus.corner_angles([(ln["x0_m"], ln["y0_m"]) for ln in p])) for p in plans]
    thick = [ln["thickness_m"] for p in plans for ln in p]
    assert min(angles) < 15
    assert min(thick) < 0.07 and max(thick) > corpus.thickest_wall(corpus.MIN_ANGLE_DEG) - 0.02
    assert {len(p) for p in plans} >= {3, 6, 12}


def test_the_bounds_refuse_a_plan_outside_them():
    t_max = corpus.thickest_wall(corpus.MIN_ANGLE_DEG)
    assert "corner of" in corpus.check_random_plan(corpus.acute(5, 0.1), t_max)
    assert "thick" in corpus.check_random_plan(
        corpus.poly([(0, 0), (6, 0), (6, 6), (0, 6)], 0.9), t_max
    )
    assert "inside the walls" in corpus.check_random_plan(
        corpus.poly([(0, 0), (2, 0), (2, 1.2), (0, 1.2)], 0.1), t_max
    )


@pytest.mark.parametrize("name", RECT_PLANS)
def test_a_rect_floor_builds_byte_for_byte_as_pinned(tmp_path, name, recorded):
    assert _rect_build(RECT_PLANS[name], tmp_path) == recorded["rect"][name]


def test_a_stated_rect_floor_builds_the_same_meshes_as_none_stated(tmp_path):
    plan = RECT_PLANS["run_on_corner"]
    unstated = _rect_build(plan, tmp_path / "a")
    stated = _rect_build(plan, tmp_path / "b", floor="rect")
    meshes = {k: v for k, v in unstated.items() if "/meshes/" in k or "/assets/" in k}
    assert meshes and all(stated[k] == v for k, v in meshes.items())


def test_every_closed_plan_is_floored_byte_for_byte_as_pinned(recorded):
    changed = [
        name
        for name, lines in _outline_corpus().items()
        if outline_fingerprint(lines) != recorded["outline"][name]
    ]
    assert changed == []
