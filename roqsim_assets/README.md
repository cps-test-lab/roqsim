# roqsim_assets

The scenery half of the substrate: one home for what a world is *made of*, so packages share a single
copy instead of each vendoring their own. Three kinds of thing, and a tool group to add more:

- **surface textures** (`assets/<Name>/`) — referenced as `roqsim_assets:<Name>` by any scene or floor
  plugin (the mobile `floorplan`, `roqsim_scenes`'s `static_scene`, …);
- **placeable props** (`models/<name>/`) — resolved by short name and placed from a world YAML via the
  core `spawn_model` plugin;
- **scene plugins** (`box`, `moving_box`, `conveyor`, `door`, … — see [Plugins](#plugins)) — the props
  that are parametric or move, registered under `roqsim.plugins` so any world loads them by name;
  the ones that do something are machines (see [Machines](#machines)), with example worlds and
  scenarios;
- **`roqsim assets`** — the import pipeline that brings an outside model in and makes it scene-ready
  (`roqsim assets --help`; `tools/README.md` walks it step by step).

Robots, sensors and pedestrians are *not* here — they are robot-family packages (`roqsim_mobile`,
`roqsim_sensors`, `roqsim_walker`). What lives here is the environment they act in.

## Machines

A machine is one entity's own procedures, offered through one handle under `machine:<name>`
(`roqsim.machine`; the line between a machine and a scenario is `docs/architecture.rst`, "Machines
and scenarios"): `start(program, **args)` returns a sequence number and is refused while busy,
`status()` says how that start ended, plus `busy`, `ready`, `cancel()`, `value(name)` and
`goal(name)`. Every program is an event timeline (`program_start`, its steps, `program_end`).
`roqsim plugins describe <name>` lists each machine's programs.

| machine | programs | start state (`home:`) | ramps | events besides start/end |
|---|---|---|---|---|
| `door` | `open()`, `close()`, `move_to(openness)` | `openness` (0..1) | `speed` (rad/s at the hinge) | `stalled`, `gave_way` |
| `conveyor` | `run(speed)`, `stop()` | `speed` (m/s, 0.1 unless stated) | `ramp` (m/s²) | `started`, `stopped` |
| `press` | `stroke(show, hide)`, `close_guard()`, `open_guard()` | `door`, `ram` (m) | its door and ram speeds (m/s) | `door_close`, `approach`, `power`, `bottom`, `return`, `door_open` |
| `sliding_door` | `open()`, `close()` | `leaf` (m) | `speed` (m/s) | `stalled` |

`press` and `sliding_door` are the examples of a machine package: generated models, used by three
stand-alone worlds in `src/roqsim_assets/worlds/`, each running one cycle of a scenario from
`roqsim_assets.scenarios`, written on `roqsim.scenario`, and ending, and the run with it
(`stop_at_end`):

- **`press_demo.yaml`** — a C-frame press whose ram strokes only behind its closed guard door; the
  strip in its die (its `die` zone, a `zone_trigger` the press carries) shows its hole at the
  stroke's bottom through `part_state`. `PressDemo` sets the strip in the die and starts the press
  once. `open_guard()` returns the ram home before it opens the guard.
- **`sliding_door_demo.yaml`** — a sliding door and a `zone_trigger` before it, and a box driven past
  it (`moving_box`, named `robot_1`). `DoorForWhoComes` opens the door when the box comes near and
  closes it two seconds after it has gone -- later if someone came back meanwhile. Someone entering
  the zone while it closes, or the leaf stalling, cancels the close and opens the door again; it
  closes once the zone is empty, so the scene ends with the door shut.
- **`light_barrier_demo.yaml`** — a `zone_trigger` across the conveyor near its discharge end, between
  two posts. `StopAtBarrier` stops the belt while a package is in it; playing the worker, it takes
  the package off a second later, and the belt runs again at the speed it had when it stopped, read
  at each stop. The barrier is not a machine: it reports, and the scene decides.

## Layout

Textures live one-per-folder under `assets/<Name>/`:

```
assets/Concrete030/Concrete030_1K-PNG_Color.png   + manifest.yaml
assets/Concrete046/…
assets/WoodFloor051/…
assets/Fabric028/…                                office carpet (ambientCG CC0)
```

Each folder holds a single Color PNG (MuJoCo loads PNG only) and an optional `manifest.yaml` with
surface properties used when a world doesn't set them explicitly:

```yaml
reflectance: 0.10     # MuJoCo material reflectance (0..1)
physical_size: 2.4    # real-world size (m) one image tile spans, so it tiles at true scale
```

## How plugins find these

The package exposes `ASSETS_DIR`. A plugin resolves a `texture:` value through
`roqsim.textures.resolve_texture`, which accepts two **explicit** forms (no cross-package name
search, so two packages can never collide on a shared name):

- **package-qualified** — `roqsim_assets:Concrete030` — the texture inside this package's
  `ASSETS_DIR`;
- **path** — an absolute / relative PNG path.

Add a texture by dropping `assets/<Name>/<Name>_Color.png` (+ optional `manifest.yaml`); it's then
referenceable as `roqsim_assets:<Name>`. Any other package can serve textures the same way — expose
an `ASSETS_DIR` and reference it as `<that_package>:<Name>`.

## Props: what a prop collides as

`roqsim assets finalize-mujoco` gives a prop **one mesh geom**, and MuJoCo collides a mesh geom as
its **convex hull**. For anything with a span under it — a trestle desk, a shelf, a chair — that hull is a solid
block filling the very opening the shape exists to leave: a robot meant to drive under the prop hits
geometry that is not there, and the contact it reports names a geom the model never named.

A prop is therefore not finished when it is reduced, textured and grounded. It is finished when what
it collides as resembles what it looks like:

```bash
roqsim assets collision audit                   # which props collide as a hull that is not the shape
roqsim assets collision diff office_table       # how far one candidate is from its own mesh, both ways
roqsim render office_table --geomgroup 2,3      # and what that looks like
```

A prop whose shape differs from its hull carries the two separately: the mesh is visual-only
(`contype="0" conaffinity="0" group="2"`), and a small skeleton of primitives carries the contacts
(`group="3"`). `office_table` and `industrial_table` are the worked examples. Every collision geom is
named, because a contact report is attributable only if the geom that produced it has one — which is
the whole reason `contact_monitor` is preferred over a proximity threshold. A solid-ish prop needs
none of this: it *is* its hull, and `audit` says which is which.

## Props: two drawn parts in one face

Two drawn geoms whose outward faces lie in one plane and overlap -- a panel flush with the side it is
set into, a rail ending in a post's face, a cylinder's end on a box -- or that share one curved surface
(coaxial cylinders of one radius) flicker as the camera moves: the depth test cannot tell which is in
front (z-fighting). A still render often looks right, so it is measured instead:
`roqsim_assets.shared_faces.shared_faces(model, data=None)` returns every such pair with where they
touch, and `roqsim assets inspect-prop` fails a prop that has one. **The remedy is to inset the
touching part by about 1 mm**, so its face sits just inside the other.

Only what a render shows is compared (`roqsim.rendering.drawn_by_default`): groups 0-2 and a window,
not fully transparent, with a material's alpha where the geom keeps the default colour. A collision
proxy (group 3) or a hidden part (group 4, alpha 0) may lie where it likes, and faces pressed back to
back or down on the floor are out of sight. Boxes, planes, cylinder ends and meshes (outward by their
winding) are compared face by face; cylinders and capsules on one axis and spheres on one centre, of
one radius, by their curved surface. A round capsule end of a sphere's radius, or another capsule's
of one radius meeting it at an angle (an elbow), shares that end's surface where their centres
coincide and passes where they lie apart, since two spheres of one radius on different centres meet
in a circle only. A touching pair no rule decides -- an ellipsoid, a heightfield, an SDF geom --
raises `UncomparableGeoms` rather than passing. Any package
can call the function in a test over its own props and worlds; this package's
`tests/test_shared_faces_shipped.py` compares every prop folder here, the hand-written MJCFs
inspect-prop never sees included, this package's worlds and the default room (`roqsim_scenes`
compares its own worlds the same way).

## Props: reusing another prop's mesh (hierarchical props)

Placeable props live one-per-folder under `models/<name>/<name>.xml` (see `models/__init__.py` and
`tools/README.md` for the import pipeline). A prop that wants another prop's geometry does **not**
copy the mesh — it references it by **relative sibling path**:

```xml
<compiler meshdir="." texturedir="."/>
<asset>
  <mesh name="wheel" file="../trolley_wheel/trolley_wheel_wheel.obj"/>
  <texture name="wheel_color" type="2d" file="../trolley_wheel/textures/wheel_baseColor.png"/>
</asset>
```

This is the sanctioned intra-package composition pattern (worked example: `humanoid_gantry` instances
the `trolley_wheel` caster four times). It resolves in **both** load paths: a standalone compile
(MuJoCo resolves `file=` against `meshdir="."`, the prop's own folder) and the `spawn_model` loader
(`roqsim.models.apply_assets` searches the model's own dir, where the `../` path also resolves).
The donor prop stays a normal standalone asset; keep its geometry facts (dims, origin, orientation)
documented in its MJCF header comment so reusers don't re-measure. Record the provenance link in the
reusing prop's `CREDITS.txt` (point at the donor's `CREDITS.txt`; don't duplicate it).

For borrowing meshes across *packages*, the core offers an `assets:` key in a model's
`.manifest.yaml` (see `roqsim/models.py` docstring) — but note it only resolves through the
spawn/loader path and the thumbnail tool, **not** in a standalone compile (opening the XML
directly), so prefer relative sibling refs whenever donor and reuser live in the same package.

## Plugins

Besides assets, the package ships a few reusable scene plugins (registered in the
`roqsim.plugins` group, so any world loads them by name):

- **`box`** / **`cylinder`** — the two **anonymous** obstacles: a rectangular box (`size`, full
  extents) and a post (`radius` + full `height`). Every other prop here is a specific object; these
  two are shape and position and nothing else, which is what a navigation experiment's scenery
  usually is. Both take a `pose` as `spawn_model` does -- `position` without `z` to sit on the floor,
  with `z` for an explicit centre, and an `orientation` that may tip them over -- plus `color` /
  `collide` / `friction` / `prefix`, and `cylinder` additionally takes `mass` (kg — unset means
  MuJoCo's default 1000 kg/m³ density, several times too heavy for anything hollow). Declared in the world YAML rather than baked into a scene,
  deliberately: a scene is what an occupancy grid gets generated *from*, so a baked obstacle lands in
  the map — and an experiment about *unknown* obstacles then has none. Round vs square is not
  cosmetic where clearance is the subject: two diagonally adjacent boxes of the cell pitch seal the
  diagonal, two tangent cylinders leave a gap. `box` defaults to `motion: physics`, which adds a free joint
  and registers it as the entity's `base_joint` — the prerequisite for `simulation_interfaces`'
  `SetEntityState`. That is how an obstacle *appears* mid-trial: roqsim never recompiles the model at
  runtime, so a box that must show up on cue is compiled in up front, parked out of the way, and
  teleported into place by the scenario (`on_reset` re-seats it between repetitions).
- **`boxes`** — the same geometry as a **list**, one entry per obstacle
  (`instances: [{pos, size, …}, …]`, each accepting every `box` key). It exists so *how many* is the
  length of a config value rather than the number of plugin entries, which is what makes an obstacle
  population a campaign factor at all: `apply_overrides` resolves a plugin by name and deep-merges,
  and refuses an override matching no plugin — so a campaign can replace `boxes.instances` wholesale
  but could never have appended a fourth `box:` entry. A list rather than a `count:` because real
  populations are heterogeneous: a generator scales the count by path length and gives each obstacle
  its own pose and size, and it — not the substrate — knows the map and the clearance rule. Names are
  `<name>_<index>` unless an entry names itself, so `SetEntityState` can still address one of them.
- **`cylinders`** — the round counterpart of `boxes`, entry for entry (`instances: [{pos, radius,
  height, …}, …]`, each accepting every `cylinder` key). It exists for the same override reason, and
  for one that is specific to round objects: a population of graspable cylinders differs in
  *diameter* at a shared height, and a modelled asset scaled uniformly cannot change one without the
  other — so a family of radii is only expressible as a list of parametric entries.
- **`moving_box`** — the same anonymous box, but **moving**: a mocap body the plugin drives at a
  constant `speed`, either along `waypoints` (fixed route, `loop` / `ping_pong`) or as a
  `random_walk` that ray-casts the compiled model ahead of itself and picks a new heading before it
  hits anything — no map file, no wall list, works in whatever geometry the world contains. Mocap
  rather than free-jointed on purpose: physics must not shove aside the obstacle that exists to
  obstruct, and a commanded motion should define the experiment rather than fight the solver. The
  walk follows the run's seed (`sim.seed` / `roqsim sim --seed`) through `ctx.rng_for`, keyed on
  the mover's address, so it has no seed of its own: one run seed replays one walk, and two movers
  in a run walk differently. `on_reset` re-seats the box, so repetition N of a campaign cell never
  inherits N-1's state.
  Use `walker` (in `roqsim_walker`) when the mover should be a pedestrian; use this when the paper says
  "a box crosses the corridor at v m/s".
- **`prop_trajectory`** — an XY **stage** that carries a prop along a path read from a 2-column CSV
  (`path`, `units`, `speed`, `origin`, `start_index` for a phase offset). Where `moving_box` is an
  obstacle that moves, this is a *conveyance*: a carrier plate on two force-driven slide joints, so
  anything resting on it is taken along **by friction** and never teleported — the contact between
  object, plate and a closing gripper stays physical. That distinction is the whole reason it is not a
  `moving_box` mode: **a mocap body cannot carry anything.** MuJoCo integrates a mocap pose
  kinematically and gives it no velocity, so friction against it sees zero relative slip and transfers
  no tangential force — measured, a mocap plate slides 45 mm clean out from under a resting cube while
  touching it the whole way (pinned in `tests/test_prop_trajectory.py`). Mocap *blocks*; a driven joint
  *carries*. Use `conveyor` for a one-axis belt an object rides, and this when the path is 2-D and
  given to you (a dynamic-grasping benchmark's object motion).
- **`conveyor`** — a velocity-driven belt an object rides via a friction pair; a machine (see
  [Machines](#machines)) with `run(speed)` and `stop()`, ramped at `ramp` (m/s²) where a world states
  one, and its live speed over ROS.
  It is a **benchtop** unit (feet at z=0.76): put a table under it with `spawn_model` — the
  `industrial_table` prop is the one the belt is laid out for (spawn it at the belt's local
  `[-0.13, 0.6, 0]`), and any other ~0.76 m top does just as well.
- **`shelf`** — a parametric chipboard shelf built from boxes (`layers`/`width`/`depth`/`height`).
- **`palm_tree`** — a parametric artificial palm-like tree: trunk on a pot, a two-tier crown of
  arching fronds, and fruit-bunch clusters with a site at each bunch centre. The library's
  foliage, and not decoration: a palm crown is a *thin, radially arranged, self-occluding* obstacle
  set with narrow passages between the fronds and the target tucked underneath — a different planning
  problem from boxes and shelves, and the reason the harvesting literature treats palm-like trees
  separately. Frond count/length/width/pitch/droop, the tier offset and the bunch list are all
  config, so a campaign can sweep crown density. Everything collides; nothing here is trim.
- **`door`** — a hinged swing-door leaf (box or the `door` / `door_glass` mesh model) inside a static
  `door_frame` casing, with a force-limited position actuator, placed by opening centre + `hinge_side`.
  A machine (see [Machines](#machines)) with `open`, `close` and `move_to(openness)`, ramped at
  `speed` (rad/s) where a world states one; a program ends when the leaf first comes within 0.02
  of its openness, and the leaf may still settle by a few hundredths after that. It starts at
  `home: {openness: …}` (closed unless stated). Passive (holds its home openness) or, when
  `controllable`, an **automatic door**: `std_msgs/Float64` `openness`/`openness_state` topics + a
  `control_msgs/GripperCommand` action `openness_goal`, and it pushes only gently — stalling on an
  obstacle, then giving up, which ends its program with the error `stalled at openness …`; an idle
  door held off its target gives way after `stall_timeout`, so a robot can push through it.
  The action reports `reached_goal` within the same 0.02 the programs end in, so ROS and the door's
  `status()` agree, and aborts a goal still moving after a full swing at `speed`, `stall_timeout`
  and 5 s; the door states both in the action's hints (`reach_tolerance`, `on_timeout`), where an
  arm's gripper keeps 0.005 and comes back succeeded. An `openness` equal to the openness last commanded
  — by a port, or by a handle `start` the physics thread has not applied yet — changes nothing
  while the door moves there or stands there; after a stall or a cancel it is a retry.
  `machine:<name>:openness` reads any door's measured openness. `color` / `frame_color` repaint the leaf and its casing, so a world can put
  its doors in its own trim colour without a recoloured copy of the model — only the leaf's *colliding*
  geometry is painted, leaving non-colliding decoration (the chrome handle) its own finish, and a glazed
  leaf should therefore set `frame_color` alone. `leaf: false` makes it a **cased opening** — a
  *Türblatt*-less door: the casing is welded, nothing hangs in it, and no hinge/actuator/ROS surface is
  created, so a wall gap reads as a doorway instead of a hole while staying a `door` in the floorplan (the
  room loops it belongs to are unchanged) and still registering as a `door` entity; `controllable: true`
  on it is refused, as there is no leaf to command. `leaves: 2` makes it a **double door**: two leaves
  of half the width, hinged on both jambs and opening together to one side, still one door with one
  openness and one ROS surface. The floorplan generator
  auto-places one per door opening (`floorplan_to_world.py --doors-map`, which carries these colours,
  forwards `leaf` and `leaves`, and takes `skip: true` for an opening something else fills).
- **`window`** — a **parametric** fixed window (glazed pane in a slim frame, boxes not meshes) for an
  opening that is glazed rather than hung: `width` / `height` / `sill` / `depth` / `frame` / colours /
  highlights are config, placed by opening centre + wall yaw like `door`; `sill` lifts it off the floor and `height`
  is measured from there. Its defaults line a window up with this library's door unit (`sill: 0`,
  `height: 2.06` is `door_frame`'s outer casing height). The floorplan generator places one in every
  `kind: window` opening, sized from the opening's width, sill and head and the wall's thickness.
- **`workbench`** — a **parametric** ESD assembly workbench (a MiniTec "Tisch Elektrisch 300": 2.00 ×
  0.70 m melamine worktop, drawer cabinet, perforated tool panel, monitor arm, overhead light frame).
  Parametric above all for its **electric lift column**: `height` is the worktop height, restricted to
  the column's real 0.695 … 0.995 m stroke, so the two catalogue positions are `height: 0.695` and
  `height: 0.995` and a campaign sweeps between them with a plain `ParameterVariationList` — no
  variation plugin and no second model. `width` / `depth` size the top, `cabinet: left|right|none`
  picks the drawer side, `superstructure: false` leaves a bare table. The uprights and light frame are
  floor-referenced; the tool panel and monitor mount ride with the worktop (0.20 m / 0.40 m above it,
  the catalogue's mounting positions), so the reach ergonomics hold at either column setting.
- **`floor_marking`** — paint on the floor: a line, the outline of a rectangle (`band`) or the
  whole rectangle (`band: 0`), in one of three patterns. `solid` (the default) and `dashed` paint one
  `color` — a lane's edge, a walkway's edge, a bay's outline; `dashed` cuts each painted side into
  `dash`-long pieces with `dash` between them. `hazard` paints diagonal warning stripes in two
  `colors`, with `stripe` / `angle` the pattern — the outline of a set-down place, which leaves bare
  floor for the load inside it, or a whole keep-clear zone. A key of another pattern than the
  marking's is refused. `pose` is its centre and yaw, `length` / `width` its outer size; by default
  a 1.4 × 1.0 m outline with a 5 cm band in traffic yellow, and hazard stripes in traffic yellow and
  anthracite 0.7 of the band wide, as marking tape is printed. Without contact and half a millimetre
  thick: a wheel rolls over it, a camera sees it, and a ray aimed at the floor returns from it. Dashes
  and stripes are cut geometry, not a texture, so they stay sharp at any distance and stripes run
  through an outline's corners.
- **`slots`** — where a worker stands to work at a body and where its hand goes, as sites on it:
  nested under the entry whose `body` (as the model names it) they are on, per slot a hand target
  (`kind: grip` → `<entry>/<slot>/grip` in the grip-frame convention, `place` → `<entry>/<slot>` +z
  up, `press` → `<entry>/<slot>` +x out of the face) at `at` (x, y, z, yaw in the body's frame),
  and stances `<entry>/<slot>/stand[_<k>]` at `stand` (`[[x, y, yaw], ...]`). `roqsim_motion`'s
  `approach` and `carry` walk to a slot's nearest stance; `docs/plugins.rst`, "Slots".
- **`ceiling_panels`** / **`duct`** / **`strip_light`** — what hangs under a soffit: a field of white
  acoustic panels over a rectangle (`area` + `panel` + `pitch`, only panels fully inside the rectangle
  are emitted), a round ventilation run between two points with tee drops into diffusers
  (`start`/`end`/`branches`), and a linear LED batten that can carry a **real light** (`emit: true`),
  so a room is lit from where the light visibly comes from. All three are visual-only and sit above
  head height, which is what lets the core `ceiling` plugin (`roqsim`) delete slab, panels, battens and
  ducts in one go for a top-down view — list `ceiling` *after* them, build order is list order. Listed
  so, each leaves out what lies above the ceiling's cut before it attaches its geometry
  (`roqsim.cut.trim_above_cut`), so opening a large building's roof costs no pass over the world per
  panel; their bodies stay, empty, and their entities still resolve. The
  panels and the deck carry a little `emission`: a ceiling faces away from every lamp in the room, so
  white panels without it render as dark grey slabs.

## Provenance & licences

Each asset folder carries its **own** `CREDITS.txt` (source + licence, and under CC BY what roqsim
changed). Only CC0 / CC-BY(-SA) assets
are committed here; see [THIRD_PARTY.md](THIRD_PARTY.md) for the convention. The bundled textures are
ambientCG / Poly Haven (CC0).
