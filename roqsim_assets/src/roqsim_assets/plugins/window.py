"""Scene plugin: a **parametric** fixed window -- a glazed pane in a slim frame, built from boxes.

The counterpart to the ``door`` plugin for openings that are glazed rather than hung: the floorplan
generator fills every ``kind: window`` opening with one, sized to the opening's own width, sill and
head and to the wall's thickness. Parametric for the same reason ``shelf`` is -- a wall's openings are rarely all
one size, and a per-width MJCF model per wall is exactly the frozen geometry the plugin pattern exists
to avoid. Like ``spawn_model`` the window is welded in place (static scenery, no free joint).

Geometry (all metres). Placed by the **opening centre** (``pose.position``, like ``door``) and the
wall direction (the pose's yaw): the pane spans ``width`` along the wall, ``height`` up from its
``sill`` (the bottom of the unit above the floor), and ``depth`` through it. Two stiles run the full
height at the sides, a head and a sill rail span between them, and the glass fills what is left inside
a uniform ``frame`` border.

Defaults are sized to sit **beside a door** from this library: ``height: 2.06`` is the outer height of
the ``door_frame`` casing (a 2 m opening plus its 6 cm head trim), so a window and a door on the same
wall top out level, and ``depth: 0.1`` is the floorplan generator's default wall thickness, so the frame
fills the reveal. To butt one against a door, place it ``width / 2 + 0.518`` m from the door's opening
centre (0.518 m is ``door_frame``'s outer half-width, so its jamb lands flush against the stile).

With the default ``sill: 0`` it is a floor-to-head unit; a window above a parapet sets its ``sill``
to the opening's, and its ``height`` to the opening's head less that sill.

Config::

    window:
      prefix: ""          # MJCF name prefix (distinct prefixes for >1 window)
      pose:                 # opening CENTRE, a geometry_msgs/Pose in the world (roqsim.pose);
        position: {x: 0.0, y: 0.0}   #   omitted components are 0
        orientation: {yaw: 0.0}      #   yaw aligns the pane with its wall
      width: 0.94         # opening width along the wall, m (default 0.94)
      sill: 0.0           # bottom of the unit above the floor, m (default 0 -- it stands on the floor)
      height: 2.06        # overall height from the sill, m (default 2.06 -- door_frame's outer height)
      depth: 0.10         # thickness through the wall, m (default 0.10 -- the default wall thickness)
      frame: 0.05         # frame border width, m (default 0.05); glass fills the rest
      glass: 0.012        # glass thickness, m (default 0.012)
      color: [r,g,b,a]    # frame colour (default a neutral grey); alpha optional
      glass_color: [r,g,b,a]  # glass colour, alpha < 1 to see through it
      specular: 0.4       # frame highlight, 0..1 (default 0.4); lower for a matt painted frame
      shininess: 0.4      # frame highlight's sharpness, 0..1 (default 0.4)
      glass_specular: 0.8   # glass highlight, 0..1 (default 0.8): seen head-on under a headlight it
                            #   greys the pane out, so a look matched to a duller glass lowers it
      glass_shininess: 0.9  # glass highlight's sharpness, 0..1 (default 0.9)

Both parts collide: the wall around the opening stops a robot, and the glass must too, or a robot would
drive through the window.
"""

from __future__ import annotations

import mujoco

from roqsim.context import Entity, SimContext
from roqsim.plugin import Plugin
from roqsim.pose import config_pose, config_pose_errors

# Defaults that make a window line up with this library's door unit -- see the module docstring.
_DOOR_MATCHED_H = 2.06
_WALL_THICKNESS = 0.10
_FRAME_RGBA = [0.62, 0.62, 0.64, 1.0]
_GLASS_RGBA = [0.60, 0.75, 0.85, 0.35]
#: (key, default) of each material's highlight, frame then glass.
_HIGHLIGHT = (
    ("specular", 0.4),
    ("shininess", 0.4),
    ("glass_specular", 0.8),
    ("glass_shininess", 0.9),
)


class WindowPlugin(Plugin):
    #: Registers an entity, so its label names that entity and it may own a
    #: ``components:`` block of sensors, controllers and monitors that attach to it.
    provides_entity = True
    _ROOT_BODY = "window"

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.entity_name = self.address
        self.prefix = self.config.get("prefix", "")
        self.pos, self.quat = config_pose(self.config)
        # Geometry. Bad values are tolerated here (kept as the default) so validate_config reports them
        # with a friendly message rather than crashing construction.
        self.width = self._float(self.config.get("width"), 0.94)
        self.height = self._float(self.config.get("height"), _DOOR_MATCHED_H)
        self.sill = self._float(self.config.get("sill"), 0.0)
        self.depth = self._float(self.config.get("depth"), _WALL_THICKNESS)
        self.frame = self._float(self.config.get("frame"), 0.05)
        self.glass = self._float(self.config.get("glass"), 0.012)
        self.color = self._rgba(self.config.get("color")) or _FRAME_RGBA
        self.glass_color = self._rgba(self.config.get("glass_color")) or _GLASS_RGBA
        self.highlight = {k: self._float(self.config.get(k), d) for k, d in _HIGHLIGHT}

    @staticmethod
    def _float(value, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _rgba(value) -> list[float] | None:
        """An ``[r, g, b]`` / ``[r, g, b, a]`` config colour as rgba; ``None`` if unset or malformed."""
        if value is None:
            return None
        try:
            rgba = [float(v) for v in value]
        except (TypeError, ValueError):
            return None
        if len(rgba) == 3:
            rgba.append(1.0)
        return rgba if len(rgba) == 4 else None

    def validate_config(self, config: dict) -> list[str]:
        errors: list[str] = []
        for key in ("width", "height", "depth", "frame", "glass"):
            if key not in config:
                continue
            try:
                if float(config[key]) <= 0:
                    errors.append(f"'{key}' must be > 0")
            except (TypeError, ValueError):
                errors.append(f"'{key}' must be a number > 0")
        if "sill" in config:
            try:
                if float(config["sill"]) < 0:
                    errors.append("'sill' must be >= 0 (it is the height above the floor)")
            except (TypeError, ValueError):
                errors.append("'sill' must be a number >= 0")
        # The frame border is taken off both sides of both axes, so anything at or past half the
        # smaller extent leaves no glass -- a frame filling its own opening is a config error, not a
        # window.
        border = self._float(config.get("frame", self.frame), self.frame)
        for key in ("width", "height"):
            extent = self._float(config.get(key, getattr(self, key)), getattr(self, key))
            if border > 0 and extent > 0 and 2 * border >= extent:
                errors.append(f"'frame' ({border:g} m) leaves no glass in a {extent:g} m '{key}'")
        # the glass sits in the frame's depth: thicker, it would stand out of both its faces
        glass = self._float(config.get("glass", self.glass), self.glass)
        deep = self._float(config.get("depth", self.depth), self.depth)
        if glass > 0 and deep > 0 and glass > deep:
            errors.append(
                f"'glass' ({glass:g} m) is thicker than the window's 'depth' ({deep:g} m)"
            )
        for key in ("color", "glass_color"):
            if key in config and self._rgba(config[key]) is None:
                errors.append(f"'{key}' must be [r, g, b] or [r, g, b, a] numbers")
        for key, _default in _HIGHLIGHT:
            if key not in config:
                continue
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
                errors.append(f"'{key}' must be a number from 0 to 1")
        errors += config_pose_errors(config, "window")
        return errors

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        child = mujoco.MjSpec()

        frame_mat = child.add_material()
        frame_mat.name = "window_frame"
        frame_mat.rgba = self.color
        frame_mat.specular = self.highlight["specular"]
        frame_mat.shininess = self.highlight["shininess"]

        glass_mat = child.add_material()
        glass_mat.name = "window_glass"
        glass_mat.rgba = self.glass_color
        glass_mat.specular = self.highlight["glass_specular"]
        glass_mat.shininess = self.highlight["glass_shininess"]

        body = child.worldbody.add_body()
        body.name = self._ROOT_BODY

        b, d, z0 = self.frame, self.depth / 2, self.sill
        inner_w = self.width - 2 * b  # glass span across the opening
        inner_h = self.height - 2 * b

        # Two stiles the full height at the sides, then head and sill spanning between them, so the
        # border is uniform and the corners are not doubled up.
        for name, x in (("stile_n", -(self.width - b) / 2), ("stile_p", (self.width - b) / 2)):
            g = body.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [b / 2, d, self.height / 2]
            g.pos = [x, 0.0, z0 + self.height / 2]
            g.material = frame_mat.name
        for name, z in (("sill", z0 + b / 2), ("head", z0 + self.height - b / 2)):
            g = body.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [inner_w / 2, d, b / 2]
            g.pos = [0.0, 0.0, z]
            g.material = frame_mat.name

        g = body.add_geom()
        g.name = "glass"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [inner_w / 2, self.glass / 2, inner_h / 2]
        g.pos = [0.0, 0.0, z0 + self.height / 2]
        g.material = glass_mat.name

        frame = spec.worldbody.add_frame()
        frame.pos = self.pos
        frame.quat = self.quat
        spec.attach(child, prefix=self.prefix, frame=frame)

    def configure(self, ctx: SimContext) -> None:
        ctx.entities.add(
            Entity(
                name=self.entity_name,
                kind="prop",
                body=self.prefix + self._ROOT_BODY,
                meta={
                    "prefix": self.prefix,
                    "width": self.width,
                    "height": self.height,
                    "sill": self.sill,
                },
            )
        )
