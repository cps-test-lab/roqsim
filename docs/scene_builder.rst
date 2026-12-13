Scene builder (human 2D floorplan + 3D review)
==============================================

``roqsim_scene_builder`` is the **scene-building addon**: eyes on a scene, an agent's and a human's. Its
MCP server exposes two native-window tools a *human* answers in —

* ``review_scene_by_human`` — a **3D** window showing whatever ``roqsim`` can load; the human
  walks/looks/pans through it and drops numbered comment **dots**, and it **blocks** until Pass,
  Fail, or a neutral comment (Enter in the comment box: a note without a call). Use it when a
  single rendered image cannot convey a 3D layout — a ported scene, a robot placement, a world
  under review.
* ``sketch_floorplan_by_human`` — a **2D** top-view window for authoring a floorplan's walls; it
  returns a finished **structured sketch** (rooms + lines + doors + prop markers, plus free-text
  descriptions) that the deterministic generator ``roqsim scenes floorplan-to-world`` turns into a
  world. The floorplan is the single
  source of truth: the generator writes it to the scene's ``floorplan.json`` and the generated
  ``scene.json`` only **references** it (its ``floorplan`` field is the relative path
  ``floorplan.json``, never an embedded copy), so ``roqsim scenes scene-to-floorplan``
  round-trips a scene back to its floorplan JSON by following that reference. The floorplan-level and
  per-room ``description``\ s ride in ``floorplan.json`` and can be edited there later with no re-bake.
  The sketch states its ``version`` (absent means 1), and every reader refuses a newer one, or
  a key it does not read at any level, naming the nearest known key, before it builds anything.
  Every writer states the least version that holds what the sketch uses: ``3`` where the sketch
  states its ``floor``, ``2`` where a line has a ``thickness_m`` or the sketch has ``columns``, else
  ``1``, so a floorplan that uses none of them still reads in a roqsim that predates them.
  See :ref:`sketch-floorplan-tool` below. The authoring loop is sketch, ``roqsim scenes
  floorplan-to-world``, then ``review_scene_by_human``, repeated until the review passes.

— and one tool that needs neither a window nor a person:

* ``render_scene`` — a PNG of a world, a model, a mesh, or a moment from a run recorded with
  ``roqsim sim --record``, rendered headless. It is how an *agent* looks at a scene, where the two
  tools above are how it asks a *human* to. See :ref:`render-scene-tool` below.

The sketch window is not the only source of that JSON. Four tools in ``roqsim_scenes`` produce the
same schema from something that already exists, leaving the generator downstream unchanged:

* ``roqsim scenes mapimage-to-floorplan`` — when the layout exists only as a *picture* (an
  occupancy-grid screenshot, a published top view). It measures a figure rather than reading a world,
  so it needs the scale in pixels per metre, and the human's job shrinks to checking the trace
  against the source in the overlay it writes.
* ``roqsim scenes gridmap-to-floorplan`` — when an occupancy grid is already in hand. Its sibling
  ``roqsim scenes gridmap-to-world`` places one prop per cell instead; the choice between them is what
  the cells *are*, obstacles or architecture, and the floorplan tool refuses grids that turn out to
  be the former rather than inventing walls through them.
* ``roqsim scenes dxf-to-floorplan`` — when the layout exists as a CAD drawing.
* ``roqsim scenes meshes-to-floorplan`` — when the building exists as meshes: a scene any importer
  wrote (USD, SDF). It reads walls with their thickness (one line per facet of a faceted curve),
  openings with width, sill and head (doors from the leaves standing in a hole, windows per glazed
  bay), and columns, from the shapes and never from names; ``--roles`` says what the shapes cannot,
  and its ``report.json`` names every object with what became of it and why. The human reviews the
  result in this window, seeded with it.

Every ``roqsim scenes`` tool, including the SDF/USD/json-ld importers and ``fuel-fetch``, is listed
with where it is covered in ``roqsim_scenes/README.md`` (*Commands*).

The image and grid tools emit axis-aligned walls only; the DXF tool keeps each drawn LINE/LWPOLYLINE
segment at its own angle, and the mesh tool each wall's own angle and thickness. A hand-drawn plan still belongs in the sketch window — the generator itself
places a wall at any angle.

To *look* at a floorplan without opening a window — a review of what a sketch produced, or the layout an
agent needs before placing anything — ``roqsim-floorplan-to-png`` (in ``roqsim_scenes``) renders it as a
top-down plan PNG with a positionable metre scale bar, taking the floorplan JSON, a scene dir, a world
YAML or a ``<package>:<world>`` ref. It draws from the same geometry the generator bakes; see the
``roqsim_scenes`` README.

It reuses the engine and MuJoCo directly rather than reimplementing them: the same target dispatch as
the CLI (:func:`roqsim.config_for_input`), the shared offscreen renderer
(:class:`roqsim.FrameRenderer`), and roqsim's shared camera navigation (first-person look/walk/fly, plus
MuJoCo's own ``mjv_moveCamera`` for the pan). The window is plain **tkinter** + Pillow (no Qt),
dark-themed.

Install and register
--------------------

``make venv`` installs the package and pulls its dependencies (``roqsim``, ``mujoco``, ``pillow``;
``fastmcp``/``click``). Register the MCP server with your client as a stdio server named
``scene-builder``, running ``roqsim-scene-builder serve``; the client then sees all three tools.

Installing the package also contributes a ``builder`` group to the ``roqsim`` command tree, so the same
three commands are reachable either way — ``roqsim builder serve`` is ``roqsim-scene-builder serve``. The
standalone script is what an MCP client is pointed at (it needs one executable, not a subcommand
path); ``roqsim builder`` is what a human already living in the ``roqsim`` tree types.

Inputs — the same as ``roqsim``
----------------------------------

``target`` accepts exactly what the ``roqsim`` CLI accepts, via the same
:func:`roqsim.config_for_input` dispatch:

* a world ``*.yaml`` / ``*.yml``,
* a baked MJCF ``*.xml`` scene,
* a model/robot reference (``<pkg>:<name>``, a bundled model name, or a path) shown alone in the
  default ``empty_room``.

The ``review_scene_by_human`` tool
----------------------------------

.. code-block:: text

    review_scene_by_human(target: str, message: str = "", settle_steps: int = 0,
                          timeout_s: float | None = None, title: str = "",
                          focus_object: str = "", size: str = "960x720") -> dict

* **target** — world / MJCF / model reference (above). A path to a missing file fails loudly.
* **title** — a short heading atop the panel in a larger font (the *what* under review). Optional.
* **message** — the question shown beside the scene ("Is the shelving reachable, not clipping the
  wall?"). Optional but recommended.
* **settle_steps** — advance physics this many steps before showing the scene (let a dropped scene
  come to rest). Default 0.
* **focus_object** — name of a scene object (a world's ``spawn_model`` ``name:``, as returned under
  ``moves``) to point the initial camera at: the window opens zoomed to fill the view with that
  object, from a viewing angle picked to have a **clear line of sight** to it (it looks over/around
  walls so the object is not hidden behind one). Empty (default) keeps the automatic camera — a
  model preview for a bare model ref, otherwise the world's ``sim.view`` or MuJoCo's default. A
  name the scene does not have opens no window: the tool raises, naming the objects there are.
* **timeout_s** — seconds to wait for a verdict before ``TimeoutError`` (default 600).
* **size** — the 3D view in pixels, ``WxH`` (default ``960x720``), the CLI's ``--size``.

Returns::

    {"verdict": "pass" | "fail" | "comment", "comment": str,   # "comment": a neutral note, no call
     "annotations": [{"id": 1, "world": [1.2, 0.3, 0.8],
                      "target": {"geom": "shelf_top", "body": "shelf"}, "comment": "…",
                      "yaw_deg": 90}],   # yaw_deg only present when a heading was dragged
     "moves": [{"entity": "industrial_table_1", "model": "industrial_table",
                "pos": [10.4, 1.15, 0.0], "yaw_deg": 90.0}]}   # props dragged in Move-Objects mode; [] if none

Each annotation is a dot the human dropped on a surface: ``world`` is the 3D hit point and
``target`` names the geom/body it landed on (``null`` if none). ``yaw_deg`` (heading about +Z,
0 = +x, CCW) is present only when the human dragged a direction while placing the dot — take it as
the yaw of a prop the dot marks.

Each **move** is a ``spawn_model`` prop the human repositioned with **Move Objects** mode on:
``entity`` is the world YAML ``spawn_model`` ``name``, and ``pos`` (x, y, and z when raised) /
``yaw_deg`` are its new pose. The window does not touch the world itself — it reports the move as intent, exactly like a
comment dot; the caller writes the pose back into the sketch/markers-map
and regenerates. ``moves`` is empty when nothing was dragged. Why a rebuild rather than nudging the
live body: a ``spawn_model`` prop is welded (no free joint), and roqsim treats the compiled
``MjModel`` as immutable at runtime — so on release the prop's ``spawn_model`` pose is edited and the
engine is recompiled (sanctioned between edits), never a ``model.body_pos`` write.

CLI (debugging)
---------------

``roqsim-scene-builder review-scene`` opens the same window with no MCP client in the loop::

    roqsim-scene-builder review-scene roqsim_scenes:depot -m "Layout ok?"
    roqsim-scene-builder review-scene roqsim_assets:industrial_table -m "Right scale?"
    roqsim-scene-builder review-scene scene.xml --settle-steps 200 --size 1280x800

It prints the verdict JSON and exits **0** (pass, or a neutral comment), **1** (fail), **2** (no
display / load error / no ``--focus-object`` in the scene), **3** (window closed without a
verdict). The reason for a 2 is one line on stderr, which is what the MCP tool relays when the
window produced no result.

The window navigates like a first-person game: **left-drag looks** (the camera turns about the eye,
not around a pivot in front of it), **WASD walks** — or the **arrow keys**, whichever hand is free —
``Q``/``E`` (or Page Up/Down) drop and rise, **Shift** is faster and **Ctrl** slower, the **wheel
flies** forward/back along the view, and right-drag pans. That is
how a building-sized world gets inspected from the inside instead of only circled from outside.
``W``/``S`` follow where you look (look down, fly down) while ``A``/``D`` stay level. The keys act
while the pointer is over the 3D view — typing in the comment box stays text.

**Double-click a surface** to drop a numbered comment dot: the click is ray-picked, so the dot names
the geom/body it hit and is drawn as a colour-coded marker **sphere in the 3D scene** — it tracks the
camera (moves, zooms, occludes) rather than floating as a 2D overlay. **Hold that second click and drag** to give the dot a heading
(``yaw_deg``), drawn as an arrow on the ground plane; a plain double-click leaves it headingless.
Each dot gets a comment field and a ✕ to remove it (the rest renumber). Type an overall comment,
then Pass or Fail -- or press Enter in the comment box (with text) for a neutral ``"comment"``
verdict, a note without a call.

Toggle the **Move Objects** button (its hover tooltip carries the hint) to reposition props instead of
annotating: left-press a ``spawn_model`` prop and drag it — the prop's own mesh follows the cursor on
its floor plane (redrawn live, no recompile) — then release to commit (the engine rebuilds at the new
pose). **Shift-drag** rotates it about its centre; **Ctrl-drag** raises or lowers it in place (the
cursor's height on a vertical plane through the prop, clamped at the floor). Grabbing a wall, the floor, or the robot is simply
a no-op (they are baked geometry with no editable pose), so the press aims the camera as usual. Each
moved prop is listed below the comment dots with an accent swatch; its ✕ resets that prop, and the
``↶``/``↷`` buttons undo/redo the last move. Every move is reported under ``moves``; camera
navigation and dot-dropping are unchanged when the mode is off.

.. _sketch-floorplan-tool:

The ``sketch_floorplan_by_human`` tool
--------------------------------------

.. code-block:: text

    sketch_floorplan_by_human(message: str = "", initial: dict | None = None,
                              timeout_s: float | None = None, title: str = "",
                              size: str = "760x760") -> dict

A 2D top-view window with seven modes — **draw** a wall (either **drag** freehand, straightened into
lines the instant the pencil lifts, or **click** a start point then **click** the end for one
straight wall), **move** a point, place a **door** or a **window** (button *Win*) opening (openings
cannot overlap on the same wall), place a **column** (button *Col*), **mark** a prop (drop a point
and name it; hold and drag a
direction to also set its heading), **delete** a wall/opening/marker — plus per-room name
boxes. The canvas is an unbounded
plane (wheel zooms, right-drag pans, a scale-bar legend shows the current scale; the view auto-zooms
to a seeded floorplan) — there is no overall room size. It returns a **finished, structured** sketch
(no raw-stroke step to post-process), at sketch ``version`` 3 where it carries a ``floor`` (what
version 3 added), at ``version`` 2 where it has a line's ``thickness_m`` or ``columns`` (what
version 2 added), else at ``version`` 1; an older sketch still reads::

    {"comment": str,
     "rooms":  [{"id": 1, "name": "room 1", "line_ids": [1, 2, 3, 4]}],
     "lines":  [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 8.0, "y1_m": 0.0,
                 "thickness_m": 0.38}],                # thickness_m optional
     "doors":  [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9},
                {"id": 2, "line_id": 1, "t": 0.8, "width_m": 1.2, "kind": "window",
                 "sill_m": 0.9, "height_m": 2.1}],
     "columns": [{"id": 1, "x_m": 4.0, "y_m": 2.0, "width_m": 0.3, "depth_m": 0.4, "yaw_deg": 0},
                 {"id": 2, "x_m": 6.0, "y_m": 2.0, "diameter_m": 0.35}],
     "markers": [{"id": 1, "x_m": 2.5, "y_m": 3.0, "comment": "office table", "in_room": 1,
                  "yaw_deg": 90}]}   # yaw_deg only present when a heading was dragged

* **lines** — independent wall segments, each with its own two endpoints and a **stable, monotonic
  id** (a split keeps the first half's id and mints a new one), so a reference like "line 3" survives
  edits. Coordinates are metres, y measured from the bottom, 2 decimals. The generator builds one wall
  box per line, centred on it; where walls meet, no two boxes show a face in one place (which flickers
  in every render): at a corner of two walls each runs on past the corner point until its end lies
  1 mm inside the other wall, closing the corner's outside at a right angle and narrowing it at others,
  and of two boxes that overlap one stands 1 mm lower. Two lines drawn over each other along their
  length still show their sides in one plane. A line's ``thickness_m`` is its wall's thickness;
  a line without one takes the generator's ``--wall-thickness``. The window draws each wall as a band
  of its thickness, edits it in the wall's row (empty: the default), and gives new walls the
  *Wall thickness* typed above the lists. Walls of different thickness close
  their corners too: each runs on by the other's half-thickness.
* **floor** — optional (version 3), ``rect`` or ``outline``: what the generator's floor and ceiling
  cover. Absent, the walls' bounding rectangle (``rect``). ``outline`` floors what the walls
  enclose, out to their outer faces, and refuses by name a wall or column that touches no room (an
  enclosed area of at least 1 m² as traced, about 1.1 m square clear) or reaches more than 2.6 m
  from one, measured inside the floor: a fin, a hairpin, a wall joining two buildings far apart. A wall run on past a corner within that is
  floored under it; a corner is measured like a fin, so one of 10° builds between walls up to
  0.23 m thick. The rule, its refusals and its reason are in ``roqsim_scenes``' README, "The floor's
  extent". The window carries it through unedited.
* **columns** — pillars (*Col* places one 0.3 x 0.3 m; its row under *Columns* edits width, depth and
  yaw, or a diameter for a round one; **move** drags it, **delete** removes it), built as colliding prisms named ``Column_NN`` (the shared look gives them
  the wall plaster), each a rectangle (``width_m`` along its own x, ``depth_m``,
  turned by ``yaw_deg``) or round (``diameter_m``), centred on ``x_m``, ``y_m`` and standing from the
  floor to the wall top. A column in a wall stands 1 mm lower than the wall, as two overlapping walls
  do, and a side of it flush with the wall's face is set 1 mm back into the column, so no two faces
  lie in one plane.
* **rooms** — the closed loops the walls enclose, auto-detected (planar faces), listed biggest-first
  and **nameable** (default ``room N``). Metadata for naming/lookup; the bake builds geometry from
  ``lines``.
* **doors** — the **openings**, each attached to a wall by ``line_id`` + fraction ``t`` (so it rides
  along its wall and is removed with it) and ``width_m`` wide. The generator cuts it from its **sill**
  ``sill_m`` (default 0, the floor) up to its **head** ``height_m`` (default the generator's
  ``--opening-h``, 2 m), on a wall at any angle, and leaves the wall standing below the sill and
  above the head (a lintel up to the wall top), each its own convex collider. Two openings may abut
  but not overlap (by more than 1 mm) on the same wall (the hover preview turns red where they would); the generator
  also refuses a sill not below its head, a head above the wall top (``--ceiling-h``) and an opening
  wider than its wall. ``kind`` says what fills it:

  - a **door** (no ``kind``, the default) gets a **swing-door leaf** (the ``door`` plugin — a hinged
    leaf with a position actuator, ROS-controllable as an automatic door), hung 1 cm proud of its
    wall's face whatever the wall's thickness, so it swings clear of the reveal; ``roqsim scenes
    floorplan-to-world``'s ``--doors-map`` overrides per door which side is fixed, which way it swings,
    how open it starts, the leaf model (``door`` / ``door_glass``), its ``color`` / ``frame_color``,
    the ``speed`` it opens and closes at, whether it is ``controllable``, and ``leaves: 2`` for
    a double door (two leaves of half the width, hinged on both jambs, one machine). A **full-height**
    opening (``height_m`` = the wall top) stays a bare doorway. ``leaf: false`` makes it a **cased
    opening** (casing welded, no leaf, no hinge/actuator/ROS). A door opening above the floor is
    refused, since a door stands on the floor, unless it is ``skip``\ ped.
  - a **window** (``"kind": "window"``) gets the parametric ``window`` plugin, sized from the opening
    itself: its width, sill and head, and the wall's thickness, 1 mm short at each side (at a
    corner, it stops at the face of the wall it meets). Its ``--doors-map`` entry may set ``depth``
    (from its ``glass`` up to that default, shallower for a frame set in the wall's reveal),
    ``frame``, ``glass`` (no thicker than that depth),
    ``color``, ``glass_color``, the frame's and the glass's highlight (``specular``, ``shininess``,
    ``glass_specular``, ``glass_shininess``), ``name`` and ``prefix``.

  ``skip: true`` in the ``--doors-map`` emits no plugin at all, for an opening something else fills or
  a deliberately bare gap. A map entry for an id the floorplan does not have, or with a key its kind
  does not read, is refused. In the window, **Win** places a 1.2 m window with its sill at 0.9 m and
  its head at 2.1 m; its row under *Doors and windows* edits the width, sill and head (an empty head
  is the generator's ``--opening-h``). A door's ``height_m`` is carried through a seeded sketch
  unchanged.
* **markers** — prop points whose ``comment`` names the model to place; dropped in **mark** mode
  and/or added from 3D-review comment dots, and carried through a wall-editing round. ``in_room`` is
  the id of the room containing the marker (computed; ``null`` if outside every room). A marker also
  carries ``yaw_deg`` (heading about +Z, 0 = +x, CCW → the yaw of the prop's ``spawn_model`` ``pose``) **only
  when the human dragged a direction** out of the point in mark mode; a plain click leaves it
  headingless (the prop is placed axis-aligned). Orientation the agent decides for a 3D-review prop
  goes in the generator's ``--markers-map`` instead (``roqsim scenes floorplan-to-world``), whose ``yaw_deg``
  overrides a sketch heading.

``title`` (larger font) and ``message`` head the right-hand panel, both wrapping to the comment
box's width — use ``title`` for the *what* ("Apartment — 3 rooms") and ``message`` for the
*instruction*.

``initial`` pre-seeds the window with a sketch (same schema): ``lines`` keep their ids, ``rooms``
restore names, ``markers`` ride along — used for *describe-and-review* (the agent drafts a candidate
sketch from a text description; the view auto-zooms to it) and for iterating. In the window: the
wheel zooms, the right button pans, and ↶/↷ undo/redo the last edit.

CLI: ``roqsim-scene-builder sketch-floorplan -m "Draw the walls"`` prints the sketch JSON and exits
0 (sent) / 2 (no display) / 3 (closed without sending).

.. _render-scene-tool:

The ``render_scene`` tool
-------------------------

.. code-block:: text

    render_scene(target: str = "", state: str = "", at: float | str | None = None, out: str = "",
                 size: str = "960x540", view: list[str] | None = None,
                 focus: list[str] | None = None, camera: str = "", no_ceiling: bool = False,
                 geomgroup: list[int] | None = None, set: list[str] | None = None,
                 inline: bool = False) -> dict

The one tool here with **no window and no human**: it renders and returns where the picture is. Use it
for "does this world look right", "where did the robot end up", "what did the run look like at
t = 12.5"; ``review_scene_by_human`` is for when a *person* must judge.

* **target** — the same shapes as above (world / MJCF / model ref), plus a raw mesh. Optional when
  ``state`` is given, because a recording names the world it came from.
* **state** / **at** — render a moment from a run recorded with ``roqsim sim --record`` (an
  ``.mcap`` file), at ``at`` *simulated* seconds or at a named moment (``"onset"``, where the run
  first moves, or ``"onset+2.5"``). It snaps to the nearest recorded sample and reports which one
  it used, so a caller sees it landed a few milliseconds off rather than assuming it did not. Omit
  ``at`` for the last sample.
* **view** / **focus** / **camera** — ``KEY=VALUE`` overrides in the world's own ``sim.view``
  vocabulary (a vector value is comma- or space-separated: ``["lookat=-3.2 -1.3 1.9"]``); an entity to
  frame on, searching for a clear line of sight (what you want indoors); or a fixed MJCF ``<camera>``
  to look through. ``camera`` owns its pose, so it excludes the other two.
* **no_ceiling** — drop a roofed world's ceiling to look into it from above.
* **geomgroup** / **set** — draw only these geom groups (``[3]`` is the collision model alone,
  ``[2, 3]`` the collider over the visual mesh), and world overrides as ``PATH=VALUE`` strings.
* **out** / **size** / **inline** — where to write the PNG (default a temp file), ``WxH``, and
  whether to return the image itself.

Returns ``{"path", "width", "height", "camera", "nbody", "ngeom"}``, plus ``{"sim_time",
"sample_index", "requested_at", "at_error"}`` when rendering from a recording.

**It returns a path, not an image, by default** — and that is the point. An agent reads the returned
path with its own file-reading tool, so the image's tokens (roughly ``w*h/750``: ~700 for 960x540,
~310 for 640x360) are paid only if it actually looks. Pass ``inline=True`` when the picture should
appear in the conversation itself -- it comes back as an image content block beside the same record,
which stays the result's structured content; the default costs about forty tokens.

CLI: this is ``roqsim render`` — the tool shells out to it rather than importing it (see *Internals*),
so every flag above is that command's own. Video (``--from``/``--to``, ``--camera-path``,
``--overlay``) stays on the CLI: a clip is a file to watch, not a picture to look at here.

Internals
---------

* **Out-of-process everything.** Both windows run as a subprocess (``roqsim-scene-builder
  review-scene …`` / ``sketch-floorplan … --json-out <tmp>``, via the shared ``window_runner``) and
  block on it, because tkinter — like any GUI toolkit — owns the main thread and cannot run inside
  the FastMCP worker thread. The subprocess writes the result JSON, which the tool reads back. A
  rendering crash therefore can never take the MCP server down. Timeout kills the subprocess; a
  window closed without a result is a loud ``RuntimeError``. ``render_scene`` shells out to ``roqsim
  render`` for the same reason and three more: this server is long-lived and must not acquire or leak
  a GL context per call, every render gets a fresh offscreen one, and the CLI and the tool cannot
  drift because there is only one implementation of the rendering itself. ``MUJOCO_GL`` is
  ``setdefault``-ed to ``egl`` for the child, so a GPU-less host can still set ``osmesa`` and be
  honoured.
* **3D review — single-threaded rendering.** The review window loads the world (``config_for_input``
  → ``Engine`` → ``setup``/``reset``), then renders **on demand** — only when the camera moves —
  through a :class:`roqsim.FrameRenderer` on the tkinter main thread. No physics loop and one
  thread, so the single-writer rule (``docs/architecture.rst`` §7) holds trivially and no snapshot
  machinery is needed. Mouse drags map to ``mujoco.mjv_moveCamera`` (the exact routine the native
  passive viewer uses); dots are ray-picked and drawn as marker spheres in the scene. The renderer
  is shared with the thumbnail tool and the RGB(-D) camera sensor (see :doc:`architecture`).
* **2D floorplan — no MuJoCo.** The sketch window is pure tkinter vector drawing on a metric,
  letterboxed canvas; its non-GUI core (the wall/room/door model, the metre↔pixel mapping, snapping,
  splitting, room detection, result assembly) is kept free of tkinter and unit-tested headless.
* **Addon.** No core roqsim package depends on this one; the suite installs and runs without it.

Roadmap
-------

* **Sketch-authored hinge side.** A door opening gets a real swing leaf (the ``door`` plugin),
  but which edge is hinged / which way it swings still comes from the generator's ``--doors-map`` (or
  its defaults), not the 2D sketch. Capturing hinge side + swing direction as the human draws the
  opening is future work.
* **Play/settle controls** in the 3D review — a play/pause to watch dynamics, not only a static view.
