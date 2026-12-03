# roqsim

The **core** of [roqsim](../README.md): a MuJoCo step loop, a plugin lifecycle, a YAML config layer, and
the two drivers that run them. This is the package everything else depends on, and the only one that
depends on no sibling — installing it gets you a simulator and the `roqsim` command tree, and nothing
that assumes a particular robot.

**No robots, sensors, scenes or props live here.** A world is assembled from sibling packages —
`roqsim_mobile` (wheeled bases), `roqsim_manipulation` + `roqsim_manipulation_assets` (arms and grippers),
`roqsim_humanoid`, `roqsim_quadruped`, `roqsim_sensors` (lidar, RGB-D, force-torque, fiducials), `roqsim_assets`
(props and surface textures), `roqsim_scenes` (imported worlds), `roqsim_walker` (pedestrians). The core
knows none of their names: it discovers them through entry points, so a package outside this
repository extends it without a change here.

**The core is ROS-free**, on purpose. ROS 2 coupling is a plugin in its own colcon package
(`ros2_ws/src/roqsim_ros_bridge`), so a campaign that does not need ROS does not install it.

## What it ships

| module | role |
|--------|------|
| `engine.py` | The step loop: compile the `MjSpec`, run the plugin lifecycle, step physics. |
| `plugin.py` | The `Plugin` base class and its hooks — `validate_config`, `build`, `configure`, `on_reset`, `pre_step`, `post_step`, `shutdown`. A plugin implements any subset. |
| `config.py` | The single-YAML config layer: `extends` inheritance, `--set` dotted overrides, per-plugin `validate_config`, and validation of the run-level `sim:` block. |
| `context.py` | `SimContext` — the one object plugins share: time, the command queue (`ctx.post`), the interface registry, the blackboard, deterministic RNG, and the stop request. |
| `registry.py`, `models.py`, `world.py`, `textures.py` | Resolution of plugins, models, worlds and textures by name across installed packages; `entry_points.py` is the one cached scan of the installed entry points they all read. |
| `runner.py` | The standalone driver (`roqsim sim`): loop, pacing, recording, and the optional viewer. |
| `scenario_adapter.py` | The `scenario-execution` `SimulationInterface` driver. |
| `capture.py`, `mcap_format.py`, `recording.py`, `state.py`, `render.py` | State recording (one mcap file per run) and everything read or drawn from it afterwards — driver-level, not plugins. `health.py` tails that file from outside the run. |
| `export_gltf.py`, `export_urdf.py`, `export_srdf.py` | A compiled world out to a glTF 2.0 file, a URDF, or a MoveIt SRDF. |
| `scene_source.py`, `scene_content.py`, `tessellate.py`, `meshopt.py` | Shared by the scene exporters: the source options and the compile, the one walk that decides what a scene contains, the primitives as triangles, and the `EXT_meshopt_compression` encoders `export gltf --meshopt` writes with. |
| `commands.py` | The `roqsim` command tree. |

Core registers twenty-one plugins, all world-agnostic (`roqsim plugins list` prints every one); among
them:

- `dummy` — adds one free-floating box and counts its own hook invocations on the blackboard. It
  validates the framework end-to-end with no assets at all, which is what the test suite asserts on.
- `spawn_model` — place any `roqsim.models` entry in a world as a prop.
- `ceiling` — with `keep: false`, *deletes* every geom lying entirely above `above_z` (default 2.5 m)
  at build time. Hiding it is not enough: contact still happens, and a roof made transparent to open the
  view stops being a roof for the lidar too — `mj_ray` skips a geom exactly when its resolved alpha is
  0, so "invisible" and "unsensed" are the same setting and neither can be had alone. Deletion is what
  lets an overhead sensor and a top-down view see in while everything else keeps its physics.
- `contact_monitor` — turn the contacts that matter into an observable, so a trial ends on a real
  contact force instead of on a tunable clearance threshold.
- `model_override` — change named model values (friction, contact masks, actuator force limits, mass)
  while a run is in progress, on an external trigger, and restore them exactly. It is what makes "the
  gripper loses the object here" a property of the world rather than of whatever drives the robot.
  Curated allowlist: fields MuJoCo cannot take at runtime are refused by name, with the reason. A
  flex's damping, friction, solref and solimp are on it.
- `flex_material` — a flex's material (Young's modulus, Poisson's ratio, damping, contact values)
  from the world, for a flex whichever model declared it, so each value is a campaign factor. Set on
  the spec before compile, since MuJoCo bakes the modulus into the compiled stiffness.

## Run it

```bash
roqsim sim roqsim_mobile:husky_demo          # a demo world from a sibling package (a viewer opens)
roqsim sim world.yaml --headless --pacing asap --steps 1000 --profile
roqsim sim world.yaml --seed 7 --record run.mcap --video run.webm
```

`roqsim` is the only name to know: `roqsim --help` lists the core's commands (`sim`, `render`, `check`
and the rest) and a group per installed package that ships tools, `roqsim <group> --help` gives one
line per tool, and `roqsim <group> <tool> --help` is that tool's
own options. `python -m pydoc <module>` has the reasoning behind one.

A world is one YAML file — a `sim:` block of run-level settings and a `components:` list, where each
entry names a plugin and configures it:

```yaml
sim:
  pacing: realtime          # realtime | asap | {factor: N}

components:
  - spawn_robot: {model: husky_a200, pose: {position: {x: 0, y: 0}, orientation: {yaw: 0}}}
    name: robot                              # names the entry, and so the entity it spawns
    components:                              # what belongs to that robot
      - diff_drive: {test_cmd: [0.5, 0.4]}
```

A component's owner is **the entry it is nested under** — there is no `robot:` key to write, and so
no way to write it wrong. A robot's own sensors and controllers come from its model manifest and need
no mention here at all; nest an entry only to add something the model does not ship.

Plugins are referenced by registered name, by `module:Class`, or by `file.py:Class` beside the world —
which is how an experiment loads its own plugin without registering anything.

> **Two rules of the world format.**
>
> The entry list is **`components:`**, in a world and in a model manifest. A top-level key a world
> does not have is refused, naming it.
>
> **Ownership is nesting, and `name:` is a sibling.** A sensor or controller belongs to the entry it
> is nested under, so there are no per-family `robot:` / `arm:` config keys. An entry's `name:` sits
> beside the plugin ref rather than in the plugin's config, and it is the *one* name an entry has:
> it labels the entry, names the entity a `spawn_*` or prop creates, and is what `disable:` and an
> override address.
>
> An entry's **address** is the dotted path of labels from the top of the document — `robot`,
> `robot.lidar` — and it is what an entity is registered under, so two robots may each carry an
> `arm` without one hiding the other. A top-level entry's address is just its label, so no existing
> world's entity names change. Three things are refused at load, because each would otherwise make
> an address mean two things: two components of one owner sharing a label; a `name:` containing
> `. * # [ ] = : /` or whitespace; and a component whose label is also one of its owner's config
> keys.

### Overriding a world from outside

`--set` and `--override` address a **component by its address** and set a key in its config:

```console
$ roqsim sim world.yaml --set components.robot.rplidar.lidar.rays=720
```

That reaches a lidar no file declares — it comes from the turtlebot4's manifest — and leaves every
key the override did not name at the model's value. The same assignment written as a document, which
is what `--override` takes:

```yaml
components:
  robot.rplidar.lidar: {rays: 720}
```

`*` matches one address segment, so a fleet-wide sweep needs no enumeration of entities the world
may not have when the campaign is written:

```console
$ roqsim sim world.yaml --set 'components.*.rplidar.lidar.range_stddev=0.05'
```

A wildcard that reaches nothing is refused like a typo — a sweep that changed nothing would otherwise
look exactly like one that worked. `*` fans out over *components*, so the segment after it is read as
a component name too.

An override can also **add** a component, which is how a campaign brings its own instrumentation to a
world it does not edit:

```yaml
components:
  robot:
    components:                       # the same key that means "what this owns" in a document
      - contact_monitor: {min_force: 2.0}
```

The added entry is wired, checked and merged exactly as though the document had declared it.

The owner must be one the document declares. A component a model's manifest supplies (a robot's
mounted `rplidar`) expands before an override can reach it, so adding under it is refused. Add
through its declared owner instead, naming the component, and the manifest fills in the rest:

```yaml
components:
  robot:
    components:
      - spawn_sensor: {}
        name: rplidar
        components:
          - contact_monitor: {min_force: 2.0}
```

Setting `enabled: false` removes a component without deleting it:

```console
$ roqsim sim world.yaml --set components.robot.oakd.oakd_camera.enabled=false
```

That makes "is this sensor present" a value a campaign can sweep rather than an edit to the world
file. The component stays addressable and stays in the run's record saying it was turned off, and a
later override can turn it back on. Disabling an entry disables everything it owns, so switching off
a robot switches off its sensors too rather than leaving them aimed at an entity that does not
exist. `disable:` in an `extends` chain is the same thing under another name.

Overriding `components.robot.model` swaps the model *and* what its manifest contributes, because
assignments are applied before expansion reads `model:` as well as after. An assignment that names no
component is refused, and the message says what the document does have — a swept parameter that
reaches nothing must never look like one that worked.

## Reproducibility

`sim.seed` in the world -- or `roqsim sim --seed N`, which wins -- sets the run's seed and announces it (a run without either draws a seed and logs it,
so it can be replayed). Plugins draw noise from `ctx.rng_for(name)`, which is **counter-based** rather
than stateful: its draws are a pure function of `(seed, run, sim_time, name)`, so a value is reproducible
without replaying the stream that preceded it — and a sensor re-run from a recording produces the same
noise the live run published. See the docstring on `SimContext.rng_for` for why a shared stateful
generator cannot do this. The run is a name: a runner gives it (`reset(run="cfg-a/3")` on the scenario
adapter, from a parameter document's `_reset` mapping), `roqsim sim --run NAME` or `ROQSIM_RUN` gives
it by hand, and a reset that names none is `#0`, `#1`, ... -- so `roqsim sim <world> --seed S --run NAME`
draws what the run of that name drew, in whatever process it ran.

Under scenario-execution the scenario owns when a run ends, and a trial publishes its outcome for the
scenario to condition on. Standalone, `ctx.request_stop(reason)` ends a `roqsim sim` run when the
trial is actually over, instead of padding it out to a wall-clock `--seconds` guessed high enough
for the slowest cell; `shutdown` still runs and files still flush.

## Extend it

Some of the entry-point groups, each read by the core and declared by the provider:

| group | contributes |
|-------|-------------|
| `roqsim.plugins` | a plugin, usable by name in any world |
| `roqsim.models` | a model (robot, prop, sensor), resolvable as `<pkg>:<name>` |
| `roqsim.worlds` | a world, runnable as `roqsim sim <pkg>:<name>` |
| `roqsim.commands` | a group of tools under `roqsim <group>` |
| `roqsim.rebuild_formats` | a format `roqsim rebuild --format <name>` writes a recording as |

Two rules the engine relies on, and a plugin that breaks either produces nondeterminism that is very
hard to trace:

- **Single writer.** Only the physics thread (the one calling `engine.step()`) touches `model` /
  `data`. External input — ROS callbacks, services, a UI — goes through `ctx.post(cmd)`.
- **No mid-run recompile.** Modify the `MjSpec` only in `build()`. At runtime use mocap writes, qpos
  writes, or the entity pool.

## Install and test

```bash
pip install -e "roqsim[test]"
python -m pytest roqsim/tests
```

Runtime dependencies are `mujoco`, `numpy`, `pyyaml`, `click` and `pillow`. Video output additionally
needs `ffmpeg` on `PATH` (checked, with a message, rather than failing mid-render); rendering a raw
mesh needs `roqsim_assets`. A video of a recording shows the whole scene from above unless told
otherwise; `--camera-path` moves the camera along keyframes (`camera_path.py`), `--overlay` paints
insets on the frames (`render_overlays.py`, extensible through the `roqsim.render_overlays` entry-point group), and
the replay window records a person flying the camera as a clip (Shift+F9). From the repository root, `make venv` installs the whole family and
`make test` runs every package's tests.

## Docs

`docs/` (Sphinx, built with `make doc`) is the source of truth: `architecture.rst` for the engine,
the plugin lifecycle and the porting playbook; `plugins.rst` for what each plugin does;
`interfaces.rst` for the endpoint model the ROS bridge serves; `developer_guide.rst` for adding a
plugin or a tool.
