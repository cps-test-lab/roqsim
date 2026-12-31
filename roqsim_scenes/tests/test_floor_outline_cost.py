"""The outline floor's cost: a plan of 1250 lines floors well within a budget. The rule walks the
cells of the trace (``wall_reach``), never pairs of lines, so its cost follows the walls' extent."""

from __future__ import annotations

import time

import _floor_outline_corpus as corpus
import pytest

from roqsim.floorplan_geometry import wall_boxes
from roqsim_scenes.cli import floorplan_to_world as fw

#: s: what 1250 lines may take: a bound far above their cost, which follows the walls' cells.
BUDGET_S = 20.0


def rooms_grid(rows, cols, size=3.0, t=0.2):
    """``rows`` x ``cols`` rooms of ``size`` metres, each wall one line between two corners."""
    out = []
    for i in range(rows + 1):
        for j in range(cols):
            out.append(
                corpus.line(len(out) + 1, (j * size, i * size), ((j + 1) * size, i * size), t)
            )
    for j in range(cols + 1):
        for i in range(rows):
            out.append(
                corpus.line(len(out) + 1, (j * size, i * size), (j * size, (i + 1) * size), t)
            )
    return out


@pytest.mark.parametrize("degrees", [0, 30])
def test_1250_lines_floor_within_the_budget(degrees):
    # 24 x 25 rooms (1249 lines) and a partition stub in one of them: a 72 x 75 m building
    lines = rooms_grid(24, 25) + [corpus.line(1250, (1, 1), (2, 1), 0.1)]
    lines = corpus.rotated(lines, degrees)
    assert len(lines) == 1250
    bbox = fw.bbox_of(lines, wall_thickness=0.1)
    whole = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    start = time.perf_counter()
    rects = fw.outline_rects(lines, whole, [], bbox, wall_thickness=0.1)
    assert time.perf_counter() - start < BUDGET_S
    assert rects
