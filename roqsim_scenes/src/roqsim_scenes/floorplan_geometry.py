# SPDX-License-Identifier: Apache-2.0
"""Re-export of :mod:`roqsim.floorplan_geometry`.

The arithmetic lives in core because a second package needs it: the ``floorplan`` plugin builds its
walls from segments, and core is where the floorplan geometry MuJoCo consumes lives
(:mod:`roqsim.floorplan_collision`). This path stays importable because three readers import it.
"""

from roqsim.floorplan_geometry import (
    OPENING_KINDS,
    Opening,
    Room,
    WallPlan,
    assign_doors,
    bounds,
    clear_span,
    column_footprint,
    column_pieces,
    cut_openings,
    label_point,
    label_spot,
    line_segments,
    line_thickness,
    plan_walls,
    point_in_polygon,
    polygon_area,
    resolve_openings,
    room_polygons,
    wall_boxes,
    wall_pieces,
)

__all__ = [
    "OPENING_KINDS",
    "Opening",
    "Room",
    "WallPlan",
    "assign_doors",
    "bounds",
    "clear_span",
    "column_footprint",
    "column_pieces",
    "cut_openings",
    "label_point",
    "label_spot",
    "line_thickness",
    "line_segments",
    "plan_walls",
    "point_in_polygon",
    "polygon_area",
    "resolve_openings",
    "room_polygons",
    "wall_boxes",
    "wall_pieces",
]
