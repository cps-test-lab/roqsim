Available plugins
=================

Built-in plugins by package. Reference each by its short name in a world file (or by
``module:Class`` / ``file.py:Class`` for your own — see :doc:`interfaces`).

The static environment — ground, light, enclosure — is **one slot**, filled either by a *world
definition* selected with ``sim.world`` (default ``empty_room``; see :doc:`architecture`) or by a
scene plugin that builds its own, such as the mobile ``floorplan`` or ``heightfield``. A fixed cell
needs no scene plugin. **Naming both is refused**, and so is carrying two such plugins: two grounds
compile into a scene that looks right and is not the one you wrote.

Which route a given environment takes follows from whether it is baked or computed. A world
definition is a builder or an MJCF file — fixed geometry, chosen by name. A plugin builds from a
config, so a sweep can vary it and each run records the values it used. An environment whose shape
is an experiment's variable is therefore a plugin.

``floorplan`` takes its building from **one of two sources**, and you pick by what you have. A
``mesh:`` is right when the building already exists as geometry (imported from CAD, or produced by
Floorplan-DSL); its json-ld supplies exact colliders. Wall **segments** are right when the walls
are the experiment's variable::

   components:
     - floorplan:
         lines:
           - {id: 0, x0_m: 0.0, y0_m: 0.0, x1_m: 6.0, y1_m: 0.0}
           - {id: 1, x0_m: 6.0, y0_m: 0.0, x1_m: 6.0, y1_m: 4.0}
         doors: [{line_id: 0, t: 0.5, width_m: 0.9}]
         height: 2.5

``floorplan: rooms.json`` reads the same shape from the file ``roqsim scenes dxf-to-floorplan`` and
the scene-builder's sketch window write, which is the usual way in. Segments build one box per wall
— visible *and* collidable, since a box is already convex, so there is no hidden companion collider
to disagree with what is drawn. A corridor width is then an ordinary config value a sweep varies and
the run's provenance records, rather than a mesh baked ahead of time that nothing downstream can
tell apart from another mesh. Naming both sources, or neither, is refused. The wall arithmetic is
shared with the mesh baker and the plan-view renderer, so a preview, a baked world and this plugin
cut the same openings, and walls meet as the baker joins them: where walls meet at a corner, a T, a
crossing or a lintel, no two boxes show a face in one place (``roqsim.floorplan_geometry.wall_pieces``);
two lines drawn over each other along their length still do. Each wall is as thick as its line's
``thickness_m`` (``thickness`` for a line without one), and a sketch's ``columns`` stand as boxes,
or cylinders where round, from the floor to ``height``. A sketch whose ``floor`` is ``outline``
is refused by name: this plugin lays its ground plane under the whole layout, and an outline floor is baked by ``roqsim scenes floorplan-to-world``.

Any endpoint-producing plugin below accepts an optional ``topics:`` map to set an endpoint's ROS
topic. An absolute name **hardwires** it, overriding the namespace+default — e.g. ``topics: {image:
/camera/color/image_raw}``; a relative name renames it inside the namespace — e.g. ``topics: {scan:
scan2}`` for a robot's second scanner. See :doc:`architecture` › Hardwired topics. The map is keyed
on the name the plugin renames by -- the endpoint's own name, not the topic it publishes on by
default -- and a key the plugin never renames is refused once the plugin has registered its
endpoints, naming the names it does rename.

A plugin **without** a ``CONFIG_SCHEMA`` accepts any key, so ``roqsim check`` and ``roqsim scenes
describe`` warn (``config-key``) about each key its ``Config::`` block does not document, and a run
logs the same warning: a misspelled key otherwise leaves its setting at the default. A warning and
not a refusal, because such a plugin may read a key it does not document. ``enabled`` written inside
a config is refused where the plugin neither documents nor names it: it is the sibling of the plugin
ref, and one level too deep it switches nothing off.

.. The catalog below is generated at build time from the roqsim.plugins entry points (see
   docs/_ext/plugin_docs.py), so it always matches the installed plugins. This note is a source
   comment and is intentionally not rendered.

.. roqsim-plugins::

ROS 2 bridge (``roqsim_ros_bridge``)
---------------------------------------

The bridge plugins live in the ROS 2 workspace (``ros2_ws/``), which is built with ``colcon`` rather
than pip-installed into the docs venv, so they are listed here by hand; they appear in the generated
catalog above once ROS is sourced and the workspace is on the path.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Plugin
     - Purpose and key config
   * - ``ros2_bridge``
     - Generic bridge: wires every endpoint declared on ``ctx.interface`` to ROS 2 (type resolved
       from the endpoint's type string; ``action``-hinted endpoints become action servers, e.g.
       ``FollowJointTrajectory`` for MoveIt2), plus ``/clock`` and ``tf``. No per-topic config —
       one bridge serves the whole world; each endpoint's own ``namespace`` (from its producer's
       config) scopes its topics/frames/actions. ``namespace`` (optional global outer prefix),
       ``tf_namespace`` (publish TF on ``/<ns>/tf`` + ``/<ns>/tf_static`` instead of the global
       ``/tf``; **topics only** — frame ids are unchanged, use ``frame_prefix`` for those),
       ``clock_rate_hz`` (default ``step`` — one ``/clock`` per physics step; a **rate** must
       divide every gated publish period or that publisher's stamps alias, and ``configure()``
       warns when one does not), ``reuse_messages``, ``rates`` (per-endpoint overrides, snapped onto the
       physics grid like every other publish rate — see the note below), ``owner``
       (optional endpoint filter for multi-transport splits), ``merged_joint_states``
       (see the note below). Also: ``node_name`` (default ``roqsim_bridge``); ``frame_prefix``
       (prefix for frame ids, default the ``namespace``); ``publish_static_tf`` (default ``true``;
       ``false`` where a ``robot_state_publisher`` publishes the same mount links); ``domain_id``
       (an isolated ROS context on that domain, so several bridges can run in one process) with
       ``strip_namespace`` (a namespace, or list, removed so the robot a bridge serves keeps
       local names on its domain). ``clock_rate_hz: 0`` publishes no ``/clock``.
   * - ``sim_interfaces``
     - ``simulation_interfaces`` control plane. Serves ``get_simulator_features``,
       ``get_entities``, ``get_spawnables``, ``spawn_entity``, ``delete_entity``,
       ``get_entity_state``, ``set_entity_state``, ``get_simulation_state``,
       ``set_simulation_state``, ``step_simulation`` and ``reset_simulation`` (relative names).
       Listed after a ``ros2_bridge`` they live on the bridge's node, and so in its ``namespace``
       (plugins configure in world order, and the bridge shares its node when it configures);
       otherwise on a node of their own named by ``node_name`` (default ``roqsim_interfaces``). No
       required config. What each does is in :doc:`interfaces`.

.. note::

   **A publish rate lands on the physics grid.** A gate is tested once per physics step, so the rates
   a world can hold are exactly ``physics_rate / k`` for integer ``k``. Every rate this bridge gates
   on — an endpoint's own ``rate_hz``, a backend hint, a ``rates:`` override, ``clock_rate_hz``, a
   merged ``joint_states`` — is snapped to the nearest of those when it is bound, and the move is
   logged in proportion to its size (silent below 0.1 %, a note below 1 %, a warning naming the nearby
   achievable rates above it). Nearest, so a snapped rate may come out slightly FASTER than asked: a
   rate meant as a ceiling has to be one the world can hold.

   At the common ``timestep: 0.002`` that makes 10 Hz and 25 Hz exact and 30 Hz a ``500/17`` —
   29.41 Hz. Where a result turns on that difference there are two ways to keep the number: ask for a
   rate on the grid, or step the world at a whole multiple of the rate you need (30 Hz is exact at
   510 Hz, i.e. ``timestep: 0.0019607843137254902``), which is the one to reach for when the rate came
   from a paper. Write such a timestep out in full: the step rate is recovered from the float, and a
   rounded one is a different grid. Both numbers,
   requested and realised, reach a recording's provenance as ``endpoint_rates``, so a run states what
   it published at rather than what it was asked for.

.. note::

   **When to set** ``merged_joint_states``. A robot with several controllers declares one
   ``joint_states`` endpoint *per controller* (``arm_controller`` does), and where those are scoped
   apart by namespace nothing publishes the plain topic a ``robot_state_publisher`` or MoveIt's
   planning-scene monitor over their **combined** ``robot_description`` subscribes to — so that
   description gets no TF and ``move_group`` never learns a current state, silently: it still logs
   that planning is ready. The bridge closes that with one extra merged publisher per group, carrying
   every member endpoint's names/positions/velocities/efforts in registration order, alongside each
   endpoint's own topic, which is unchanged.

   Which endpoints form a group is a fact about the *stack* — how many ``robot_description``\ s it
   runs — that the world cannot answer, so it is declared::

       components:
         - ros2_bridge: {}                                # "auto" (default): group by entity
         - ros2_bridge: {merged_joint_states: true}       # one /joint_states across all entities
         - ros2_bridge: {merged_joint_states: false}      # never merge
         - ros2_bridge:                                   # groups stated outright
             merged_joint_states:
               - {topic: /cell/joint_states, owners: [ur10e_left, ur10e_right]}

   ``"auto"`` merges each **entity**'s controllers into the scope they share (``dual/left`` +
   ``dual/right`` → ``/dual/joint_states``) and keeps separate robots separate — right without any
   declaration, because one entity is one physical robot however the stack is arranged. Two arms that
   are two entities but *one* description (what ``arm_controller``'s ``joint_prefix`` exists for) need
   ``true`` or an explicit group; ``auto`` warns when more than one entity publishes joint states here
   so that case is not silent. Controllers already sharing one topic get no merged publisher: they
   meet on the wire, and both ``robot_state_publisher`` and MoveIt accumulate partial joint states.

.. note::

   **When to set** ``tf_namespace``. By default the bridge publishes TF on the global ``/tf``, which is
   right for a single robot owning the tree. But a namespaced Nav2 bringup follows the multi-robot
   convention of remapping ``/tf -> tf``, so *its* TF lives on ``/<robot>/tf`` — and tooling that
   assumes that convention (notably ``scenario_execution``'s ``NamespacedTransformListener``, which
   subscribes ``<namespace>/tf``) then never sees the bridge's ``odom -> base_link``. The symptom is a
   stack that looks healthy while a transform lookup hangs forever, e.g. scenario_execution's
   ``init_nav2`` stuck on *"Waiting for transform map -> base_link"*.

   Set ``tf_namespace`` to the robot's namespace so the bridge joins that tree::

       components:
         - ros2_bridge: {tf_namespace: a200_0000}   # -> /a200_0000/tf, /a200_0000/tf_static

   It must match the namespace the consuming stack uses, and it is **all or nothing**: every publisher
   of a link in the chain has to agree on one topic. Note this scopes the TF *topics* only — frame ids
   (``odom``, ``base_link``) are untouched; namespace those with ``frame_prefix`` if needed. The
   global frames ``world`` and ``map`` are never namespaced.
   Setting the bridge's ``namespace`` does **not** do this: tf2_ros's broadcasters hardwire the
   absolute ``/tf``, which is exactly why this option exists.

.. _transport-only:

Transport plugins and the scene-only consumers
----------------------------------------------

A bridge publishes what the other plugins built; it adds nothing to the model. Such a plugin sets the
class attribute ``transport_only = True`` — ``BridgeBase`` does, so every transport inherits it,
including one you write — and every tool that wants the *scene* rather than a running simulation builds a
preview engine (``Engine(cfg, preview=True)``), which leaves it out: ``roqsim render``, ``roqsim scenes
describe``, the scene-review window (``roqsim_scene_builder``), ``roqsim export web/urdf/srdf/moveit``,
``scene-to-map`` and ``roqsim sensors coverage``. The ROS bridges are identified by name where they do
not resolve, so each of these tools **builds a ``*_ros`` world without ROS installed**. The tools that
only draw or export geometry (``skip_unloadable=True``) also skip any other plugin whose ref does not
resolve and warn, naming it — geometry is unaffected for a transport, but the other way to get there is
a misspelt ref.

``roqsim check`` leaves the transport out of its load too, but first validates the config of every
plugin the world declares, so it still needs the bridge's package: on a world whose bridge does not
resolve it fails at the ``config`` stage.

``roqsim sim`` keeps both by default: a simulation genuinely needs its transport, so an unresolvable
``ros2_bridge`` there stays the loud failure it should be (source ``ros2_ws/install/setup.bash``).

``--no-communication`` is the deliberate exception, for opening a ``*_ros`` world in the viewer on a
machine with no middleware installed:

.. code-block:: console

   roqsim sim depot_nav2.yaml --no-communication

It is not the render path's rule with a flag on it. Two differences, both because this one is a
*simulation*:

- Only a plugin that can be **identified** as transport goes — its class declares ``transport_only``,
  or its ref is one of the bridges ``roqsim`` names for ``--ros``. An unresolvable ref that is neither
  stays in the world and still fails the build, because there it is a misspelt plugin that would have
  changed the run.
- The run then **communicates with nothing**, and says so on every start: nothing published (no
  ``/clock``, no TF, no sensor topics, no odometry), nothing received (no ``/cmd_vel``, no goals, no
  services). An external stack sees a simulator that was never started, and a robot it would have
  driven stands still. Use it to look at a world, never to run its experiment.

``--no-communication`` and ``--ros``/``--tf-namespace``/``--sim-control`` are refused together rather
than silently ordered.

Nothing is required to know the flag exists, either. When a world's *only* unresolvable plugins are
its bridges, the failure says so and names both ways out; a bare "unknown plugin ``ros2_bridge``"
sends the reader hunting for a typo that is not there.

Model plugin manifests
----------------------

A robot's controller and sensors are intrinsic to the *model*, not the *world*, so they ship with
the model in a ``<model>.manifest.yaml`` manifest next to its MJCF. A spawn plugin pulls them in
automatically, so a world just spawns the robot -- and the same applies to a *device* with more than
one sensor in it: the bundled ``realsense_d435`` is a D435i, so its manifest carries the ``imu``
component at the inertial module's own frame, and ``spawn_sensor: {model: realsense_d435}`` yields
both ``camera/imu`` and the colour stream. A world that models the IMU-less D435 sets ``enabled: false`` on that
component (which is also how "does this device have an IMU" becomes a campaign factor):

.. code:: yaml

   components:
     - spawn_robot:
         model: turtlebot4
         pose: {position: {x: 0, y: 0}}   # diff_drive, the RPLIDAR and the OAK-D come with it
     - ros2_bridge: {}

An arm's manifest can also carry an **eye-in-hand sensor**: a camera among the arm's components rides
its flange, exactly as one among a mobile base's components rides the base -- there is no per-family
mount key to choose between. The
``open_manipulator_x`` model ships the MJCF ``d435_color`` camera at ROBOTIS's own RealSense mount pose
but deliberately leaves ``realsense_d435`` OUT of its manifest -- the arm provides the mount, the world
decides whether anything renders from it, at what rate, and whether it reprojects to a point cloud.

The same applies to ``spawn_arm`` (``roqsim_manipulation``): ``{model: ur10e}`` pulls in that
arm's ``arm_controller``; and to ``spawn_sensor`` (``roqsim_sensors``): ``{model: realsense_d435}``
pulls in its ``realsense_d435`` capture plugin.

**Where a spawn puts things is checked at every reset.** An arm's ``home``, a model's keyframe, a
robot's or a prop's ``pose`` -- once every plugin's ``on_reset`` has applied them, the engine reports
any two bodies that start inside one another deeper than the contact's tolerance: one WARNING in the
run's log naming both sides, the entity each belongs to and the depth, and the same finding as a
``roqsim check`` warning. Left alone, the contact solver separates them on the first steps with
forces that fling them, and the run fails later looking like a controller fault. Nothing is refused;
an overlap that is meant is excluded from collision and is then not reported
(:ref:`architecture §2 <2-lifecycle-reference>`).

An **eye-in-hand** camera, or any sensor that rides something that moves, is
``spawn_sensor: {attach_to: <body>, attach_prefix: <carrier prefix>}`` -- the same spelling
``fiducial_marker`` uses, welding the mount to a body of a robot or arm declared earlier in the
document, with ``pose`` then read relative to that body -- which is what a datasheet or a
CAD drawing states, and what a world-frame pose cannot be once the carrier moves. An arm whose own
MODEL ships a camera needs none of this (three do, and their manifests offer the capture plugin);
this is how every other arm gets one, without a per-trial MJCF edit that travels badly and is
invisible to anyone reading the world. It is mutually exclusive with ``motion:``: a mount that
rides a body has its pose from that body, so moving the sensor means moving what carries it.

A **device a robot ships with** is a ``spawn_sensor`` nested among the robot's components, usually
in the robot's own manifest. It hangs from a real **frame** of the robot, the link the vendor
description attaches it to: ``parent_frame`` names a body of the robot or an entry of its manifest's
``frames:`` block, and ``pose`` is the ``origin`` the robot description passes the device's vendor
macro, verbatim. A device model's ``mount`` body is the frame that origin places, so the device sits
where ``robot_state_publisher`` would put it, and its chain is published from that frame, as the
description's is. A ``parent_frame`` that is neither a body nor a frame of the robot is refused when
the document expands, with a did-you-mean and the robot's frames listed; ``roqsim catalog model
<robot>`` lists the frames too.

The ``pose`` is an offset from ``parent_frame``: a ``geometry_msgs/Pose`` in the shape
``roqsim.pose`` reads everywhere, whose omitted components are **zero** -- there is no resting
height to fall back on as there is for a world spawn of a robot, and no ``pose`` puts the device
at the frame itself. That is also how a world or a campaign moves a device: it overrides the
device's ``pose`` (``robot.rplidar.pose.position.z=0.1``), and the record states the frame and the
offset. ``pos``/``rpy`` keys are refused with the ``pose:`` they mean.

A mounted device inherits the robot's prefix (its own is ``<robot prefix><name>_``) and namespace.
Its components are addressed ``<robot>.<name>.<plugin>``, and a robot manifest overrides one by
nesting it under the device. The device publishes its frame chain as static TF. Its scan frame is
the mount's ``frame_id``, else the vendor default the device manifest declares as ``frame_id:``; a
device whose vendor names none needs one on every mount. A device whose vendor macro prefixes its
links with a ``name`` parameter declares that default as ``device_name:``, and a second mount of it
on one robot sets its own, as a second instance of the macro would: two mounts that would publish
any one frame name are refused. A device that declares no ``frames:`` chain has no vendor frame to
hang from, and a robot mount of it is refused naming the device. The ``spawn_sensor`` and
``spawn_robot`` entries below have the keys.

A world puts another device on a spawned robot's frame the way the robot's manifest does, by
nesting it in that robot's ``components:`` -- in the document, or added under the robot's address
from an override -- with ``parent_frame`` naming the frame and ``pose`` the origin on it. To
replace the robot's own device there rather than add beside it, switch that one off by its label::

   - spawn_robot: {model: turtlebot4}
     name: tb4
     components:
       - spawn_sensor: {model: realsense_d435, parent_frame: oakd_camera_bracket,
                        pose: {position: {x: 0.0584, z: 0.09676}}}
         name: d435
       - spawn_sensor: {}
         name: oakd
         enabled: false

A standalone mount takes the same ``motion:`` key a prop does, with the same three answers, and it
is what a trial needs to place a sensor at run time -- a viewpoint the campaign varies, a camera a
scenario repositions between phases. ``static`` is the default and welds the mount into the model,
so nothing can move it and a placement naming it is refused rather than ignored. ``driven`` makes
it a mocap body: it holds the pose it is given, nothing that touches it shoves it off, and -- the
part a free joint gets wrong -- it does not fall. That is what a sensor on a mast or a ceiling is.
``physics`` hands the pose to the solver, which for an overhead camera means the camera drops to
the floor; ask for it only when the mount is meant to fall, be pushed or be carried.

- **Override** a default: declare the same plugin inside that robot's/arm's ``components:`` block —
  your entry wins (e.g. add ``test_cmd``/``test_target``, or change ``lidar`` ``rays``). Nothing is
  duplicated. Matching is on the **label**: the entry's ``name:``, else its plugin ref, among that
  owner's components. There is no entity key to name — an entry belongs to the entity whose block it
  sits in — which is what makes an override an override: a controller that named its robot instead
  could sit anywhere, and one declared outside the block would run *alongside* the manifest default
  rather than replacing it, leaving two controllers on the same actuators and a config with no
  visible effect.
  The override is **partial**: keys you do not mention keep the model's manifest values, so adding a
  ``test_cmd`` does not cost you the model's wheel geometry or actuator names. Per key, what the
  world says wins; nested values (e.g. ``topics:``) replace the manifest's mapping outright rather
  than being deep-merged. To start from the *plugin's* own defaults instead of the model's, opt out
  with ``default_plugins: false`` and declare the plugin fully.
- **Switch one off** with ``enabled: false`` -- as a sibling in the document, or from an override::

     roqsim sim world.yaml --set components.robot.oakd.oakd_camera.enabled=false

  The component is not deleted: it stays addressable, stays in the run's record saying it was turned
  off, and a later override can turn it back on. Disabling an entry disables everything it owns.
- **Opt out** entirely: set ``default_plugins: false`` on the ``spawn_*`` config.
- **Derive one manifest from another** with ``extends:``. ``unitree_g1_dex1`` is a ``unitree_g1``
  plus hands, and says exactly that -- rather than repeating the base's locomotion and lidar blocks
  as a second copy for someone to keep in step by hand::

     extends: unitree_g1        # a roqsim.models ref, or a path beside this manifest
     components:
       - arm_controller: {...}
         name: left_arm_controller

  What is inherited is **components, not geometry**: a derived model keeps its own MJCF. The base's
  components come first, so a derived entry with the same label is the one that runs. Cycles raise.
  A manifest may not carry ``sim:`` at all -- and neither may anything it extends -- because a model
  is a component of a world, and the run's seed, pacing and contact overrides belong to the world
  being run rather than to something included in it.

- **Add a manifest** for your own model: drop a ``<model>.manifest.yaml`` beside the MJCF listing the
  plugins (same shape as a world's ``components:``). Its top level takes ``components``, ``extends``,
  ``assets``, ``fov``, ``frames``, ``frame_id``, ``device_name``, ``license`` and, on an arm,
  ``end_effector`` (where ``spawn_arm`` mounts a tool) and nothing else: a key outside that set is
  refused with the nearest known one named, since nothing reads it and a manifest loaded
  without it would look configured. The entity name is filled in for you, and each
  injected plugin also inherits the spawn's ``prefix`` — so a build-time plugin that welds geometry
  onto a spawned body (e.g. ``fiducial_marker`` with ``attach_to: wrist_3_link``) resolves the
  prefixed body name without the world having to know it. A downstream ``ur10e_custom.manifest.yaml``
  could, for instance, ship an ``arm_controller``, an eye-in-hand ``realsense_d415``, and a
  ``fiducial_marker`` on the wrist (:doc:`architecture` §4, *Model discovery*).

A ``model:`` name is resolved across **all** installed packages, so a world can spawn a model that
lives in a different package from the spawn plugin. Register a package's models once::

   # pyproject.toml
   [project.entry-points."roqsim.models"]
   roqsim_assets = "roqsim_assets.models"   # module exposing MODELS_DIR

Then ``{model: conveyor}`` finds it by bare name (or ``{model: roqsim_assets:conveyor}``
to be explicit). A model that reuses another package's meshes need not copy them — add an
``assets: <provider>`` key to its ``<model>.manifest.yaml`` to borrow that provider's mesh/texture
dirs (e.g. ``assets: roqsim_manipulation_assets`` for a custom arm variant that keeps the stock meshes).

.. code:: yaml

   # turtlebot4.manifest.yaml — shipped next to turtlebot4.xml (abridged)
   frames:
     # vendor fixed links this MJCF flattens into base_link, published as static TF
     - {name: shell_link, parent: base_link, pose: {position: {z: 0.0942}}}
     - {name: oakd_camera_bracket, parent: shell_link, pose: {position: {x: -0.118, z: 0.05257}}}
   components:
     - diff_drive: {max_linear_vel: 0.46, max_angular_vel: 1.9, wheel_accel_limit: 0.9,
                    cmd_vel_timeout: 0.5, odom_rate_hz: 62.0, publish_joint_states: false}
     - joint_state_publisher: {rate_hz: 62}   # every joint, wheels and suspension, in one message
     - spawn_sensor:                  # the RPLIDAR A1 device model, at its vendor joint
         model: rplidar_a1
         parent_frame: shell_link
         pose: {position: {x: -0.04, z: 0.098715}, orientation: {yaw: 1.5707963267948966}}
         frame_id: rplidar_link
       name: rplidar
     - spawn_sensor:                  # the OAK-D Pro device model, at its vendor joint
         model: oakd_pro
         parent_frame: oakd_camera_bracket
         pose: {position: {x: 0.0584, z: 0.09676}}
       name: oakd
       components:
         - oakd_camera:               # renders: needs a GL backend (roqsim selects one on import)
             topics: {image: oakd/rgb/preview/image_raw, ...}   # the TurtleBot 4's names
     - bumper: {geoms: [body_collision], zones: {bump_front_center: [-0.314, 0.314], ...}}
     - range_sensor: {site: cliff_front_left, max_range: 0.15, lazy: true, ...}   # x4 cliff, x7 IR
       name: cliff_front_left
     - imu: {pose: {position: {x: 0.050613, y: 0.043673, z: 0.0844}}, topic: imu, rate_hz: 62}
     - pose_publisher:                # the base in the world, its mouse and IR receiver on it
         poses: [{frame: ., child: turtlebot4}, {frame: mouse, relative_to: base_link}, ...]
         rate_hz: 62
         topics: {poses: _internal/sim_ground_truth_pose}
       name: gt

The second half is the Create 3 base's own sensor surface -- bumper zones, cliff and IR proximity
sensors, IMU, and the ground-truth streams its vendor's simulator adapter reads -- declared on the
model because the reference robot carries them, on the topic names that adapter's shipped parameter
files expect, and ``lazy`` so a world that never launches that stack publishes none of it. See
:doc:`create3_stack`.

Selecting a policy
------------------

A policy-driven controller can be pointed at a different checkpoint with ``policy:``::

   - spawn_robot: {model: unitree_g1}
     name: robot
     components:
       - g1_locomotion: {policy: g1_stand, station_keeping: true}

``policy:`` names a directory under the family's ``policy/`` holding ``<name>.spec.yaml`` and its
checkpoint (an absolute or relative path to a spec also works, for an out-of-tree policy). The spec
declares the observation layout, the joints the policy commands, the joints it merely *observes*, the
control gains, and the envelope it was trained for -- so adding a policy is dropping in a directory, not
editing Python. Omit the key and the controller uses its bundled default, unchanged.

Note the envelope is recorded, not enforced: outside it a policy does not fail, it balances worse.
Check it against what a world actually contains (``spec.envelope.check_payload(mass)``) rather than
trusting prose to be read.

Navigation: a mover the simulator drives itself
-----------------------------------------------

A trial usually needs more than the robot it is measuring: a second robot in the aisle, a pedestrian
crossing, a cart that goes somewhere rather than along a fixed polyline. Those are *apparatus*, and
``navigator`` drives them from inside the simulator -- it plans with A\* over a grid rasterized from
the world's own wall geoms, so there is no map file, no localisation, and nothing on the ROS graph
but the robot under test.

It builds no geometry. It moves the entity of the entry it is nested under, and how that motion
reaches the physics is its ``output``:

.. list-table::
   :header-rows: 1
   :widths: 12 20 68

   * - output
     - moves
     - cost and what it is for
   * - ``drive``
     - a ``spawn_robot``
     - Calls the ``RobotHandle.drive(vx, vy, w)`` the entity's controller published -- the *same*
       entry point the ROS bridge writes ``/cmd_vel`` into. ``diff_drive`` still does its own inverse
       kinematics, acceleration ramp and wheel-encoder odometry, so the wheels really turn and the
       thing can slip. A full articulated robot in the solver: use it when the opponent's dynamics
       are part of the experiment.
   * - ``mocap``
     - ``spawn_model: {motion: driven}``
     - Writes the body's pose. **Zero solver DOFs** -- collision geometry the robot's lidar and
       contacts see, and nothing for the physics to integrate. The cheap default for any opponent
       whose wheel dynamics do not matter.
   * - ``walker``
     - a ``walker``
     - The pedestrian: seventeen mocap bodies and a gait, also zero DOFs. Registered by
       ``roqsim_walker``, not listed here -- outputs resolve from an entry-point group, so an
       out-of-tree embodiment needs no edit to ``roqsim_nav``.

.. code-block:: yaml

   components:
     - spawn_robot: {model: turtlebot4, pose: {position: {x: 4, y: -3}}}
       name: cart
       components: [ {navigator: {speed: 0.4, goals: [[4, 3]]}} ]

     - spawn_model: {model: graspable_box, pose: {position: {x: 2, y: 1}}, motion: driven}
       name: pallet
       components: [ {navigator: {speed: 0.3, goals: [[-2, 1]]}} ]

``roqsim sim roqsim_nav:nav_opponents`` is the worked example: five encounters in one room, every
mover navigated by the simulator itself -- a robot and a pedestrian swapping places, two
omnidirectional bases head-on, two robots where both look and only one steers, a patrolling walker,
and a robot given a goal beyond an obstacle its planner cannot see. Add a ``spawn_robot`` with a
stack of its own and they carry on around it.

**Routes.** ``route_mode: plan`` (the default) runs A\* between the given points -- they are goals.
``route_mode: exact`` makes the path *be* the given polyline: straight legs, no planner, nothing
that routes around anything, for replaying a recorded or scripted trajectory. A mover a model steers
(``avoidance.steer``: ``orca``, ``give_way`` or any other) cannot walk one, and a world asking for
it is refused at load: the model pushes it off the given legs, and with no planner nothing takes it
back round a wall or a body it was pushed past. Steer it on ``route_mode: plan`` with ``tracker:
pure_pursuit``, which plans round the walls and passes each point on crossing it. A goal inside the
body of something standing is reported, once per run, as a warning and the event ``goal_covered``
(its ``goal`` and what stands on it, ``by``), by a mover that looks ahead (``avoidance.stop``, the
default; one with ``stop: false`` looks at nothing and reports nothing); it is never counted as
reached by that, so a route is to place its points clear of what stands. ``autostart: false`` holds
the mover at its first point until something starts it, so a world can own the trajectory --
identical in every repetition, visible in a campaign's config diff -- while a scenario owns only its
timing (``entity_navigate_start``).

**Dwell.** ``dwell`` is how long a mover stands at a route point: one number for every point,
``[lo, hi]`` for a random pause at every point drawn from the run's seed, or one entry per route
point, the mover's start first (``[3, 0, 0]`` on a route of two goals). On a route of one goal,
two bare numbers are read as ``[lo, hi]`` for every point, so its per-point list is nested:
``[[3, 3], [0, 0]]``. The start's entry is a wait before the mover sets off, once a run, counted
from its route's first tick (after ``start_route`` with ``autostart: false``), in every route mode
and tracker, on its route or steered by a model. On a looping route it is also the dwell on coming
back to the start, so a ``0`` there removes both; to set off at once and still pause on coming
back, end the route at the start and dwell there: ``goals: [A, start]``, ``dwell: [0, 2, 2]``. That
is for ``tracker: waypoint``: ``pure_pursuit`` slows to a stop short of a goal the next leg starts
from, and may never pass it. A route that gives the start again as its first goal has two entries
for it, and stands out both. With no goals the start is the route's one goal and its dwell is stood
once. A route sent to the mover, and the configured one it resumes afterwards, start with no wait.

**A goal the planner cannot reach ends the route as failed**, where the mover stands: it is never
driven along a straight leg through the wall the planner could not get round. A goal given up on
after ``recovery.max_recovery`` attempts is skipped, and the route reports that when it ends. Either
way ``route_status`` carries an ``error`` naming the goal, a nav2 action aborts, and
``entity_navigate`` fails the trial (with ``check: false`` it succeeds, saying the route did not
arrive) -- a route that did not reach its goals is never reported as an arrival.

**One block says how a mover behaves around what its plan did not contain.** ``avoidance:`` carries
three independent capabilities, each one question with one answer:

.. code-block:: yaml

   avoidance:
     stop: true          # look ahead and hold until the way is clear      (default)
     steer: give_way     # which shared model gives way for it, or `none`  (default: none)
     reroute: false      # remember what stopped it and plan around it     (needs `stop`)
     lookahead: 0.6      # ...and the probe's tuning, in the same block

They are deliberately not a ladder. A walker steers without ever stopping -- which is how every
existing pedestrian world behaves -- and an ordered scale from "ignore" to "reroute" cannot express
that. Keeping them separate also means there is no combination table to learn.

Which you want follows from what the mover is *for*:

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - the mover is...
     - write
     - because
   * - a scripted obstacle that must be in the same place at the same time in every repetition
     - ``{stop: false, steer: none}``
     - Reacting to the robot under test makes its trajectory a function of that robot's behaviour,
       which is the coupling a controlled trial removes. Pair it with ``route_mode: exact``.
   * - traffic that should not be driven into, but whose path must not change
     - ``{stop: true}`` (the default)
     - It holds and resumes on the leg it was on. Nothing it meets can alter where it goes.
   * - traffic sharing a corridor, which should get past
     - ``{stop: true, steer: give_way}``
     - Both sides of a head-on encounter pass each other on the side each is on, or alter course to
       their own right where they are on one line, so the pair parts instead of stopping nose to
       nose.
   * - a mover that must reach its goal whatever is parked in the way
     - ``{stop: true, steer: give_way, reroute: true}``
     - It remembers what stopped it and plans around. The only setting that lets an encounter change
       the planned path -- do not use it for a mover whose route is the experiment.
   * - a pedestrian
     - ``{stop: false}``, the default navigator a ``walker`` gets; ``{steer: give_way, stop: false}``
       to give way
     - A walker steers or does nothing, and does not look ahead. A nested ``navigator`` asking for
       ``stop: true`` changes that.

**Steering goes round everything that moves on the floor**, not only other navigated movers: a
robot driven by its own stack, one standing still and a pushed cart each join the world's model as
an agent that does not give way, measured from its state every tick: a thing whose root body moves
freely (a mocap body, or one on a free joint), not one hinged or sliding in place (a door, a gate,
a drawer), as a disc of its extent in the plane. A pass keeps ``clearance`` between the two discs
(``params: {clearance: 0.24}``, m) and ``clearance_time`` more for each m/s they close at (0.06 s):
``give_way`` on the closing speed itself, ``orca`` by growing each disc by half the clearance and
``clearance_time`` times its own speed, so two keep ``clearance_time`` times the sum of their speeds
-- their closing speed head-on and past one standing. A mover's disc is the world's
``avoidance.agent_radius`` (m, > 0), or else the one its embodiment declares for avoidance
(``NavOutput.agent_radius``: a walker's is a person's, 0.23 m, narrower than its model's hips,
whatever ``radius`` it plans with), or else its ``radius``, or else its measured footprint; the
planner's inflation is not changed by it, and ``radius`` does not change a disc its embodiment
declares. Of the entities without a navigator, only
one whose body is its tree's root joins: one nested in another rides inside its carrier's disc.

``give_way`` passes a mover crossing its way behind it, on the side it comes from. A mover crosses
as it goes: where its body faces, within 60 degrees of how it moves, else how it moves, so a
neighbour pushed a little sideways while facing its way does not cross it, and a cart pushed
across its way does; a mover reads itself the same way. One coming the other way, standing or
going its way is passed on the side it is on, judged against how the two face relative to each
other, so both of a pair choose alike, or beside its heading where the other stands not facing it,
or the two face alike or close in across its way. For one on its line, it gives way to its ``side``
(right by default). ``ignore`` applies to steering as to stopping, in both models.

Two settings are worth knowing before a scene misbehaves. ``lookahead`` is clear corridor measured
from the mover's **front**, so it is how far short of something it halts -- the 1.2 m default is
sized for a fast or large mover and will look like stopping for nothing on a small slow one.
``width`` is the corridor swept, and it is not read from the model: it is the body **plus the
clearance the mover should keep**, and widening it makes the mover stop earlier for everything, not
just fit better.

``stop`` is the forward probe. The planner's grid holds static walls and nothing else, so a mover
also looks ahead along the corridor it is about to occupy, and what it sees is exactly the complement
of the grid: a body with degrees of freedom, or a mocap body -- precisely what ``wall_polygons``
refuses to rasterize. A wall at a corner is the planner's business and never the probe's. The
probe never sees its own mover, and ``ignore: [...]`` names entities it never stops for; both take
an entity whole, so a walker's own limbs are not in its way and ``ignore: [walker_1]`` passes a
walker's legs as well as its pelvis. Holding is
the default response, because a stopped mover is still on its path and resumes on the leg it was on,
while a re-routing one has quietly changed a trajectory the experiment may have been holding fixed.

What is in the way is judged against the **corridor** the body is about to occupy, filled in and
looked at every tick: ``width`` across, from the front of the mover's body to ``lookahead`` beyond
it, from the bottom of the body to its top (the floor, for a mover standing on it), laid along the
path ahead -- bent where the route turns, not straight along the heading, so a robot standing past a
corner the mover turns at is not in its way. A thing that moves counts when any of its geoms,
visual ones included, reaches up into the mover's own ``obstacle_height`` band: a robot's tower is
part of the robot, and seeing the tower is seeing the whole robot, while a mat it walks over is not
in its way. Where it is in the corridor is where its body is, its collidable geoms by their extent:
a robot's base, a walker's legs and hips, not its arms. What is in the way is what reaches past
the front of the body, along whichever side of the body it is going: a thing already inside the
body that reaches past it is in the way at once, and one beside the body -- a walker abreast, a
shoulder touching -- is not. Nor is what goes along the way at least 0.8 times as fast as the mover:
walkers side by side, or one a step behind another, do not hold each other up. A thing's velocity
is measured from where its root body has been over 0.3 s, so one whose pose is written has one.
What the mover holds by a weld moves with it and is not looked for. The same corridor decides
holding and setting off, so a mover
never sets off to pass something closer than it would have stopped for; one held for a robot that
drives across its way and on waits until the robot's body has left the corridor, and
``clear_time`` after.

An embodiment can declare ``avoidance:`` keys for what it moves (``NavOutput.avoidance_defaults``);
a world's own key wins, and the navigator logs each value it takes from its output. The ``walker``
output declares a corridor a person's body wide, ``width: 0.46``, so a walker abreast of another at
a person's spacing is beside it, not in its way.

**How fast it meets it** is ``decel``. Without it (the default) a mover walks at its speed until
something is within ``lookahead`` and then stands at once, as above. With it, the speed follows the
gap ahead: the probe looks ``horizon`` seconds ahead at its speed (never less than ``lookahead``),
and the speed is never more than that of a stop at ``decel`` short of what is in the way, so the
mover slows on that stop's curve from as far out as it needs, to stand ``stop_gap`` short of what
stands or comes the other way and ``wait_gap`` short of a mover crossing ahead. Something that
appears inside that stopping distance, or a crosser that stops being passable, drops the speed to
what the gap then allows within a tick. A mover crossing that will have left the corridor before it
gets there is passed without slowing, and so is one that will reach the point where their ways cross
after it does: of two crossing, the one that gets there first goes first, and within 0.1 s of each
other, the one coming from the other's right. One moving along the way is followed, at its speed and
that of a stop in the gap left, and never stood for. Once the way has cleared and ``clear_time``
has passed, the speed rises to the set speed with the time constant ``tau``.

**A crosser seen coming** is ``margin``. Without it (the default) a mover judges a crosser only once
it is in its corridor, by who reaches the crossing first. With it, it judges a crosser before it is
in the corridor by one model, the same function wherever a crosser is judged
(``CautionProbe.clearance``, ``CautionProbe._anticipate``).

*Bodies.* Both are discs: the mover's of radius r_m, half its ``width``; the crosser's of radius
r_o, the farthest its collidable geoms reach from its root body in the plane (a mesh by its own
bounding box, which can reach further than it), measured the first time the mover's probe meets it
in a run (a person's 0.23 m until then; the walker measures about 0.33 m as a crosser).

*Motion.* The crosser is at p with velocity u, as the mover perceives it, and is taken to hold u.
The mover walks along its route ahead, the polyline γ(σ) of arc length σ from where it is, and is
taken to change from its pace v_0 to a speed v at the rate a = ``decel`` and then hold it:

.. math::

   \sigma_v(t) =
   \begin{cases}
     v_0\,t + \tfrac{1}{2}\,\operatorname{sgn}(v - v_0)\,a\,t^2, & t < t_1 = |v - v_0| / a,\\
     v_0\,t_1 + \tfrac{1}{2}\,\operatorname{sgn}(v - v_0)\,a\,t_1^2 + v\,(t - t_1), & t \ge t_1,
   \end{cases}
   \qquad x_v(t) = \gamma\big(\max(\sigma_v(t), 0)\big),

so v = 0 is the mover standing where it would stop, not where it is (with a = 0, σ_v(t) = v t).

*Clearance.* The predicted least gap, edge to edge, within the horizon H, taken on the times
t_k = k Δt:

.. math::

   d(v) = \min_{0 \le t_k \le H} \big\lVert p + u\,t_k - x_v(t_k) \big\rVert - (r_m + r_o)

*Crosser.* A thing is judged when it is perceived (:mod:`roqsim_nav.perception`: from
``eye_height``, within ``fov``, after ``reaction``, kept in mind ``memory``) and, with
t^* = argmin_t ‖p + u t − γ(v_set t)‖ the time of the closest approach of the centres at the
mover's set speed, e the unit direction of the route there, u_∥ = u·e and u_⊥ = e × u:

.. math::

   \lVert u \rVert \ge v_{min}, \qquad
   |u_\perp| > \max\!\big(v_{min},\ \tfrac{1}{2}\,|u_\parallel|\big), \qquad
   0 < t^* < H.

*Decision.* Over the speeds V = {v_set · k / N : k = 0..N},

.. math::

   v^* =
   \begin{cases}
     v_{set}, & d(v_{set}) \ge s,\\
     \max\{v \in V : d(v) \ge s\}, & \text{if that set is not empty},\\
     \operatorname{argmax}_{v \in V}\, d(v), & \text{otherwise},
   \end{cases}

the least v* over every crosser, eased to at ``decel``. Where v* ≤ v_hold and the mover has slowed
to v_hold, it is held, as for what is in its way, and sets off after ``clear_time``. A crosser
already in the corridor it passes first only where d(v_set) ≥ s, taken with v_0 = v_set (the mover
going on at its set speed, not at the pace it has slowed to), and otherwise stands ``wait_gap``
short of it.

*Tie.* With σ_c the mover's arc length and τ_c the crosser's time to where their ways cross (both
going straight on), the mover does not slow for the crosser where

.. math::

   \big|\,\sigma_c / v_0 - \tau_c\,\big| \le \tau_{tie}
   \quad\text{and}\quad
   h \times (p - x_0) > 0
   \quad\text{and}\quad
   o \in K,

h its heading and x_0 its position: at a tie the one with the other on its left goes first, as
people do. A rule between two binds only where both keep it, so K holds the movers that keep it
themselves: those whose navigator perceives, looks out for crossers (``stop``), judges them at a
``margin`` and is steered by no model (``NavigatorPlugin.keeps_tie_rule``). A scripted robot is not
in K and is given way to at a tie as at any other time. A crosser that gives way shows it only in u;
nothing else is read for it, a robot and a walker alike.

.. list-table::
   :header-rows: 1
   :widths: 10 20 44 8 18

   * - Symbol
     - Name
     - Meaning
     - Unit
     - The ``walker`` declares
   * - s
     - ``margin``
     - the gap, edge to edge, kept from a crosser
     - m
     - 0.4
   * - H
     - ``horizon``
     - how far ahead the prediction runs
     - s
     - 3.0
   * - a
     - ``decel``
     - the rate the mover changes speed at, in the model and when it slows
     - m/s²
     - 1.0
   * - r_m
     - ``width`` / 2
     - the mover's disc
     - m
     - 0.23
   * - r_o
     - (measured)
     - the crosser's disc: the farthest its collidable geoms reach from its root, in the plane
     - m
     - per body; 0.23 until measured
   * - v_min
     - ``_CROSSING``
     - slower than this, a thing is standing, the corridor's to meet
     - m/s
     - 0.05
   * - Δt
     - ``_PREDICT_STEP``
     - the step the prediction is taken at
     - s
     - 0.05
   * - N
     - ``_EASE_STEPS``
     - speeds tried between standing and v_set
     - --
     - 20
   * - v_hold
     - ``_EASE_HOLD``
     - eased this slow, the mover is held
     - m/s
     - 0.05
   * - τ_tie
     - ``_TIE``
     - within this of each other at the crossing, a tie
     - s
     - 0.1
   * - K
     - ``keeps_tie_rule``
     - the movers that keep the tie rule themselves
     - --
     - walkers on their route; no steered or scripted mover
   * - v_set, v_0
     - ``speed``, pace
     - the mover's set speed, and the speed it is paced at now
     - m/s
     - the world's

What is perceived follows perception's own parameters (``reaction`` 0.4 s, ``memory`` 4 s, ``fov``
75°, ``eye_height`` 1.64 m for the walker, and ``GRACE``, 0.2 s out of sight that does not restart
a sighting). While a model steers the mover, the model judges what crosses, and ``margin`` is not
read. The walker's 0.4 m is 0.8 m centre to centre between a person (0.23 m) and a TurtleBot
(0.164 m), the predicted distance at which pedestrians keep going first before a robot. A
``margin`` without ``decel`` would do nothing, and is refused at load; a world that sets
``decel: 0`` and no ``margin`` takes no ``margin`` from its embodiment.

.. code-block:: yaml

   avoidance:
     horizon: 3.0        # s: how far ahead it looks, at its speed (0: lookahead only)
     decel: 1.0          # m/s^2: the speed follows the gap ahead (0: stands at once)
     stop_gap: 0.3       # m: stands this short of what stands or comes the other way
     wait_gap: 0.85      # m: ...and this short of a mover crossing ahead (default: stop_gap)
     clear_time: 0.39    # s: the way stays clear this long before it walks off
     tau: 0.54           # s: walking off, its speed rises with this time constant (0: at once)
     margin: 0.4         # m: the predicted gap, edge to edge, it keeps from a crosser, or it slows

While a model steers the mover (``steer``), the probe looks only ``lookahead`` ahead, whatever
``horizon`` says, and stands ``stop_gap`` short of a mover crossing as of anything else, not
``wait_gap``, and never holds it for a thing already reaching into its body, which the model is
steering it away from: the model deals with what is further and with who passes whom, and the probe
is the last resort for what steering has not cleared, so it does not stop a pass the model has under
way.

The ``walker`` output declares the values above too, so a walker with ``stop: true`` meets what is in
its way at a person's pace without its world writing any of them.

**Stepping aside on its route** is ``sidestep``, for a mover that does not steer (``steer: none``,
``stop: true``). What stands in its route -- standing, coming the other way, or going its way slower
than it, or what it would pass closer than ``clearance`` -- has it take, every 0.1 s, the heading
with the freest way: of the headings within 90 degrees of its route's, every 15 degrees, each looked
along with ``clearance`` more each side, the one that brings it nearest a point ``back`` metres on
along its route. It never goes further than ``max`` from its route, steps aside as soon as what is
in its way is ``onset`` away at its own pace (sooner for what comes the other way), and walks back
to its route once past, keeping ``clearance`` on the way back too: what stands beside it, off the
route, such as someone else still standing aside, it passes on the freest heading toward its route,
not the shortest. A goal it walks round beside its route, a corner, is passed once it is past it
along the route, not only within ``arrival_radius`` of it, so it does not turn back for it (one it
dwells at it reaches). With no heading free it walks its route, standing before what is in it; off
its route, where that would pass someone standing closer than ``clearance``, it stands where it is,
slowing at ``decel`` and held by its probe once at a crawl. Someone coming the other way it passes
on the side away from them, and on its right when they are on its line, so two meeting head-on step
to opposite sides; once it has chosen a side it keeps to it, and takes the other only where nothing
on its own is free. A mover crossing its route is waited for, as above. Leaving and rejoining the
route are events: ``sidestep`` with where it leaves, ``sidestep_back`` with how far aside it was.
The ``walker`` output declares ``{max: 1.0, onset: 2.2, back: 4.85, clearance: 0.24}`` (m), and
``sidestep: false`` keeps a walker on its route, standing before what is in it; a mover whose output
declares none keeps to its route and stands.

.. code-block:: yaml

   avoidance:
     steer: none
     stop: true
     sidestep: {max: 1.0, onset: 2.2, back: 4.85, clearance: 0.24}

**What it perceives** is ``perception``. Without it (the default) the probe and the model look at
everything that moves, wherever it is: right for a robot under a navigator, which is apparatus. An
embodiment that stands for a person declares what it sees (``NavOutput.perception``), and then its
probe and its model meet only what it perceives. Seen is a clear sight line from an eye
``eye_height`` above the bottom of its body to a part of the thing -- the centres of up to four of
its geoms, visual ones included -- within ``fov`` degrees of its heading; walls, shelves, door
frames and other movers block it, its own body and what it holds do not. What comes into sight is
perceived once it has been in sight ``reaction`` seconds, a moment out of it (0.2 s) not starting
that over; what goes out of sight stays perceived ``memory`` seconds where it really is, then is
forgotten. At the first look of a run, what is in sight is perceived at once. What already reaches
into its body is in its way whether it perceives it or not. It looks only at what is within the
reach of its probe and its model, and beyond it by what it and a thing can close within
``reaction``, so the reaction runs from coming into sight; a mover with nothing near casts no ray. A
world's keys win over what the embodiment declares, each value taken is logged, and ``perception:
false`` keeps a mover seeing everything. The ``walker`` output declares ``{eye_height: 1.64, fov:
75, memory: 4.0, reaction: 0.4}`` (m, degrees to each side, s, s). A model that cannot limit an
agent to what its mover perceives (``AvoidanceModel.perceive``) is refused, when the world loads,
for a mover that perceives and steers by it; ``give_way`` and ``orca`` can. Each mover's navigator,
and the world for a thing that moves with none, also tells the model where its body faces
(``AvoidanceModel.face``), which another can see, standing or moving, whatever moves it;
``give_way`` reads which way to give way from that, and from where the other is and how it moves,
never from its preferred velocity, and ``orca`` ignores it.

.. code-block:: yaml

   perception:
     eye_height: 1.64    # m above the bottom of its body
     fov: 75             # degrees to either side of its heading
     memory: 4.0         # s: what went out of sight is kept in mind this long
     reaction: 0.4       # s: what came into sight is acted on after this long

``reroute`` is the opt-in that changes that: it remembers where it was stopped as a disc that
expires, and plans around it. The memory is what makes it work -- the grid is static, so a mover that
merely re-planned would return the same path and drive into the same obstacle for ever. It is
deliberately not a costmap: a handful of discs, stamped onto a copy of the raster at plan time and
nowhere else. A thing crossing its way is not remembered: it is passing, and the mover waits for it
rather than going round where it happened to be. ``recovery`` is separate again, for a mover that
is wedged rather than merely blocked. Standing out a dwell is not being wedged.
Waiting for traffic is not being wedged: the probe holding a mover, its model holding it back for
another agent (``AvoidanceModel.holds``: ``orca`` does where another agent rules out what it wants,
not only a wall), the probe slowing or holding it to let a crosser go first (``margin``), and a
mover standing to look along its way before it sets off (below) are all waiting. One rule for
all of them. Without ``reroute`` a mover that waits never recovers, however long it waits: its
progress clock is rebased for as long as it waits, as a mover that promised its path is never
talked into a recovery. ``yield_time`` applies only with ``reroute``: the wait does
not count toward ``stuck_time`` for that long, after which what it waits for may stand there for
good and recovery is how it gets round.

A mover that perceives and is steered by a model **looks before it sets off** after its model held
it or pushed it aside. A model that keeps moving an agent it holds (``AvoidanceModel.drifts_held``:
``orca``) drifts it, and it faces where it drifts, which can turn its back on what it gave way to
for longer than ``memory``; neither its model nor its probe gives way to what it does not perceive.
So once the model lets it go, it goes only along a way that has been in its view for ``reaction``,
the time a thing there needs to be perceived: a way it has not seen along it turns to on the spot,
and the time restarts whenever the way leaves the view, as a person turns and looks before stepping
off. The way is in view when the path its body sweeps is: within ``fov`` of its heading less that
path's angular half width where it would stand short of a thing (``atan(width / 2 / stop_gap)``, 37
degrees for a walker). A push aside is the model turning its way more than ``fov`` less that half
width (38 degrees for a walker) from its route's while something it perceives is within the
probe's ``lookahead`` plus its width; a wall alone pushes nothing. A way it already sees as it is
let go, it takes at once, and having gone along it, it goes as before until it is held or pushed
again: at its corners, with nobody near, it never looks. While a thing it
perceives comes at it, it does not stand to look: its model answers for it. A look that has gone on
as long as ``memory`` becomes a hold, said once as a warning and the event ``look_held``; it is a
wait like the others (above), which ``reroute`` bounds at ``yield_time``, and the mover never walks
off along a way it has not seen. Only a mover whose output turns it on the spot while it holds does
so (``NavOutput.turns_in_hold``: the ``walker``); a ``mocap`` or ``drive`` mover, which holds still,
goes as before, as do a mover on its route, one steered by ``give_way``, which holds a held agent
still, and one backing off in a recovery. A ``fov`` no wider than that half width would never show
it a way, and is refused when the world loads.

``steer`` names the local model, resolved from the ``roqsim_nav.avoidance`` registry -- ORCA is one
implementation, RVO2's solve ported to Python, walls included. Every mover joins the model whether or not it
steers, because opting out of yielding is not opting out of existing: a mover the others cannot see
is one they drive into. A robot under test, having no navigator at all, joins as a non-yielding agent
whose state is overwritten from ground truth, so the others go round it and it is never pushed.

**Every key, and its default.** ``roqsim plugins describe navigator`` publishes the navigator's
schema: each key with its type, unit and default, and for the ``avoidance``, ``planner``,
``recovery`` and ``action_names`` blocks the keys each accepts. A key it does not name is refused at
load, at the top level and inside a block alike, with the nearest key it knows. The ``drive``
output's keys (``kinematics``, ``heading_gain``, ``max_angular_vel``, ``turn_in_place``,
``min_speed``, ``face``) and the ``mocap`` output's (``yaw_rate``) are in the same schema. Each
output declares which of them it reads (``NavOutput.config_keys``), and under a named ``output`` a
key it does not read is refused -- ``kinematics`` under ``output: mocap``, ``yaw_rate`` under
``output: walker``.

**The goal interface.** ``goal_endpoint``, ``actions`` and ``action_names`` say which actions a
mover answers and under what name, in the owner's ``namespace``. nav2's ``navigate_to_pose`` and
``navigate_through_poses`` send a route; ``start_route`` (``roqsim_nav_interfaces/StartRoute``) runs
the configured one and is a ROS action only when ``goals`` is set. Each returns the route's sequence
number, which ``route_status`` reports once applied; ``cancel_route`` stops the mover. Those two are
not on ROS.

The route endpoints are read as a machine's ``start``, ``status`` and ``cancel`` are: a route sent
gets a sequence number, and ``route_status`` latches ``finished`` and the error under it. Where they
differ:

- a route sent (``navigate_to_pose``, ``navigate_through_poses``) overtakes the running one, where a
  machine refuses a start while busy;
- ``start_route`` releases the configured route of a navigator with ``autostart: false``, once: once
  it ran, or once any route was sent (a cancel does not undo either), it starts nothing until a
  reset and returns the number last applied; with ``autostart`` on, it never starts anything. A sent
  route that finishes hands back to the configured route, held or not;
- ``cancel_route`` takes no argument: it stops whatever runs and returns a number of its own, latched
  finished with no error, and the cancelled route's number never finishes, so its caller learns of
  the cancel from a larger number. A machine's ``cancel`` can name the start it cancels (by its number
  or a token), and finishes that start with the error ``cancelled``.

In process, the handle's ``send_goals(goals, exact=True)`` sends one route that is walked as given
-- straight legs between its points, the planner not asked and the avoidance model's steering not
applied, its forward probe still stopping the mover; no recovery, no corner cut by the tracker, and
its last point stopped at within 1 cm rather than at ``arrival_radius`` -- for a caller that has checked the legs
itself, as a way of :mod:`roqsim_nav.lattice` is checked. The next route is planned again. A mover
a model steers says once, as a warning, that the model does not steer it on such a route.

Carrying the route in their names, the navigator's commands stay apart from a machine's ``start`` and
``cancel`` on an entity that has both -- a walker with hands, moved by its navigator and running its
``humanoid`` -- so a scenario's ``entity_call`` names either by the entity alone.

**It closes its loop on ground truth**, not on ``read_odom`` -- which would be the wrong frame (odom,
zeroed each reset, against a world-frame grid) and the wrong instrument (an opponent's trajectory
must not become a function of wheel slip, hence of contacts with the robot under test). A mover with
realistic localisation error is a different experiment.

Navigation: detecting a collision
---------------------------------

A navigation trial usually fails by touching something, and ``contact_monitor`` is the observable
for that. It watches the whole entity it is nested under -- its root body's subtree (chassis *and*
wheels) and every other root the entity owns (``Entity.bodies``: a walker's limbs, which are bodies
of the world rather than children of its pelvis) -- and reports any contact against a geom outside
its ``ignore`` list::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - contact_monitor: {ignore: [floor], min_force: 1.0}

Three things are worth knowing before reaching for a proximity check instead:

* **Define the exception, not the rule.** A wheeled robot is in permanent, intended contact with the
  ground, so the plugin's contract is "everything counts except what you list". Listing what a robot
  may touch is short and stable; listing what it may not is neither. An ``ignore`` entry that matches
  no geom logs a warning rather than passing silently — that mismatch is exactly how a ground plane
  starts being scored as a collision.
* **A latched report is a failed trial.** With ``latch: true`` (the default) the report stays true
  after the robot bounces off, because a trial that hit something does not become clean again. Set
  ``latch: false`` for a live "am I touching anything right now" signal.
* **A flex is a side like a geom.** A MuJoCo ``<flexcomp>`` touches things through its vertices and
  elements, not through geoms, and MuJoCo reports its side of a contact with geom id ``-1``. The
  watched set holds the flexes the entity owns -- those whose vertex (or node) bodies all lie in its
  bodies, such as a soft pad in an arm's end effector -- so an entity that is only a flex is
  watchable, ``ignore`` may name a flex, and the report names a flex side ``flex:<name>[v<i>]`` (or
  ``[e<i>]`` for an element). The ``-1`` is never looked up as a geom, which would have made every
  flex contact a collision of the model's last geom.

The endpoint payload carries the geom pair and the time of the *first* qualifying contact, so a
failure is attributable rather than merely flagged.

Over ROS 2 it is a ``std_msgs/Bool`` on ``collision`` — the same topic and type a Gazebo stack's
contact-sensor aggregator publishes, so a scenario's failure check ports between simulators
unchanged. The topic is *relative*, so it is scoped by the entity's namespace: two robots spawned
with ``namespace: a`` / ``namespace: b`` get ``/a/collision`` and ``/b/collision``, each attributable
to its own robot. Un-namespaced, two monitors publish on one ``/collision``, which is still a usable
"did anything hit something" signal but tells you nothing about which robot — and one monitor's
``False`` interleaves with the other's ``True``, so only a test *for* ``True`` is meaningful there.

.. note::

   Check the **value**, not the arrival of a message. The monitor publishes at ``rate_hz`` from the
   first step, including ``False``, so a scenario action that merely waits for data on ``/collision``
   fires immediately and fails every trial. A Gazebo aggregator that only starts publishing after a
   contact makes "wait for any message" look correct; it is not portable.

**Where is it touching me?** ``contact_location`` is the one a *controller* reads.
``contact_monitor`` latches a verdict for the end of a trial; this one is replaced every step and
reports the region being touched — its centre in the robot's own frame, and whether that region is a
point or a line::

   - spawn_robot: {model: ridgeback}
     name: robot
     components:
       - contact_monitor:  {ignore: [floor], min_force: 1.0}          # did it touch?
       - contact_location: {ignore: [floor], merge_radius: 0.02}      # where, right now?

Three things about it:

* **A region, not a point.** A tactile skin reports one sensing area firing as a point contact and
  several adjacent ones as a line. MuJoCo already computes a position per solved contact, so the
  region is the set of simultaneous qualifying positions and the classification is their count — no
  taxel grid is modelled and none needs to be. ``merge_radius`` is where a skin's spatial resolution
  enters: two solver contacts closer together than one sensing area cannot be told apart by the real
  device either, and without it every flat push reads as a dozen separate areas.
* **In the robot's frame by default.** ``frame: base`` is what a rule like "contact on my left"
  needs, and it makes a reading independent of where the robot is standing. ``frame: world`` is
  there for logging against a map.
* **Read it through the blackboard inside a control loop.** The endpoint is rate-limited for
  logging; ``ctx.blackboard.get(f"contact_location:{address}")`` hands back a callable giving the
  current reading at full step rate — the same convention ``contact_monitor``
  (``contact:{address}``) and ``force_torque`` (``ft:{label}``) use, and the one a per-step control
  law needs.

**Which switch?** ``bumper`` is the one a base's *safety stack* reads. A real bumper
is a shell with a few switches behind it: it reports which zone is depressed, not where. Each zone is
a range of bearings of the base frame, a contact whose bearing falls in it presses it, and every
zone is its own ``bool`` endpoint under ``bumper/<zone>``::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - bumper:
           zones: {bump_left: [0.94, 1.57], bump_front_center: [-0.31, 0.31], bump_right: [-1.57, -0.94]}
           geoms: [shell]                 # the geoms that ARE the bumper; default: the whole subtree

* **A zone is a bearing sector** -- ``[from, to]`` counter-clockwise from ``+x``, and a sector with
  ``from > to`` wraps through ``+/-pi`` (a rear zone is ``[2.6, -2.6]``). That is the rule the
  Create 3's own simulator uses to zone its bumper, and it holds for any shell that wraps a base; a
  flat bumper bar declares one zone spanning its width. A contact outside every zone presses
  nothing, which is what a bumper that is not there does, while ``contact_monitor`` still reports
  the collision.
* **Name the shell.** Gazebo's contact sensor sits on the bumper link alone, so a beam across the
  robot's roof presses no switch there; ``geoms`` / ``geom_prefixes`` restrict this plugin the same
  way. Left unset, the whole subtree is the shell, like ``contact_monitor``.
* **A bool per zone, no vendor message.** A stack that wants its vendor's envelope around the bit
  (a ``HazardDetection`` with the zone as its frame) assembles it in its own adapter node from
  these topics; the simulator publishes the switch. The endpoints are ``lazy``, so a world whose
  stack never subscribes pays nothing for them.
* **Not latched, and read through the blackboard** (``bumper:<address>``) inside a control loop,
  as ``contact_location`` is.

**Whose friction is it?** ``contact_pair_override`` answers the question per-geom friction
cannot. It is the pair-scoped member of a family: ``sim.contact_override`` sets the same three
parameters for every contact in the world, and ``model_override`` changes named model fields mid-run. MuJoCo
combines two geoms' values by taking the **maximum**, so a geom's friction is a floor on every
contact it takes part in and never a statement about one of them. Two consequences follow::

   - contact_pair_override: {a: {entity: robot}, b: {entity: crate}, friction: 0.35}
     name: robot_on_crate
   - contact_pair_override: {a: {entity: crate}, b: {geom: floor}, friction: 0.3}
     name: crate_on_floor

* A pair cannot be made *less* frictional than either side already is -- lowering one geom does
  nothing while the other stays high. A robot whose model leaves its body geoms at MuJoCo's default
  1.0 pins every contact it makes to at least that.
* Two different pair frictions sharing one object are not expressible at all. A crate sliding on a
  floor at 0.3 while a robot pushes it at 0.35 has no per-geom assignment, because the crate's own
  value is a floor on both.

An explicit pair carries its own friction and wins over the combination rule, which is MuJoCo's own
answer and what this plugin declares. Its ``solref``, like every contact's, is subject to MuJoCo's
floor for the integrator the world runs under (:func:`roqsim.solref.solref_floor`: two steps, or
about one under ``discrete``, depending on the damping ratio and ``solimp``). ``sim.contact_override``
refuses a time constant below it and ``roqsim check`` warns about a flex's; a pair's is passed
through as stated, because the plugin builds before the integrator is resolved. Each side is named
independently as an ``entity``, a ``body`` or a ``geom``, because a real pair mixes kinds -- the
floor is a geom while the thing sliding on it is an entity, as in the second line above. An
``entity`` or ``body`` pairs every geom of that subtree: a robot base with twenty collision geoms
against a five-geom crate is a hundred pairs, and asking a world to enumerate them is how a pair
silently misses the one that actually touches.

One sharp edge, because it overrides two things and not one: a declared pair is added to MuJoCo's
contact list **without consulting** ``contype``/``conaffinity``, so overriding the friction between
two geoms that were deliberately non-colliding *makes them collide*. Two boxes with
``contype="0" conaffinity="0"`` generate no contacts between them, and four the moment a pair is
declared. Point this at a sensor-only or decorative geom and that geom becomes solid.

**A side cannot be a flex.** A ``<pair>`` names two geoms and MuJoCo has none for a flex, so a
flex's contacts keep the combination rule whatever is declared. A side that is one -- a ``geom:``
naming a flex, or an ``entity`` / ``body`` whose subtree owns a collidable flex -- is refused rather
than paired geom by geom, since the flex is often the very part that touches. Set a flex's contact
on the flex itself instead: ``<contact friction="..." priority="..."/>`` in its ``<flexcomp>``, where
a higher ``priority`` than the other side makes its friction the contact's outright.

Unlike the observation plugins above it, this one is **not** nested under an entity: it names both
sides, so it sits at the top of a document. Declaring the same two geoms twice is refused rather
than resolved -- MuJoCo keeps both and uses one, and which is not something a world should have to
know.

**How close did it come?** ``clearance_monitor`` is the companion, and deliberately its opposite
number. Contact is a bit: every configuration that does not touch scores identically, which is the
right failure criterion and a poor thing to optimise. Distance is the same question asked
continuously, so the two together give a verdict and a gradient over one geometry::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - contact_monitor:   {ignore: [floor], min_force: 1.0}   # did it touch?
       - clearance_monitor: {ignore: [floor], distmax: 3.0}     # how close did it come?

Both are **components of the robot** — nested under the entry that spawns it, so ownership is the
shape of the document and there is no entity name to spell wrong. Their ``ignore`` lists should
agree: if one excludes the floor and the other does not, clearance reads zero forever while contact
reads clean, and the two describe different worlds.

By default clearance is to the nearest of everything the robot could touch, walls included. To
report one separation per kind of obstacle, give each its own monitor with ``entities``: only the
named entities' geoms count, a walker's limbs with its pelvis. ``hit_geometry: true`` adds their
collision-group geoms that do not collide, which for a walker are its arms. A named entity
counts while it is present, so one the world starts absent is measured from the moment it
appears, and an absent walker is absent limbs and all. The monitor's own side is the whole entity
it is nested under as well, so one under a walker watches its limbs beside its pelvis; ``body``
narrows it to one body and that body's subtree::

   - clearance_monitor: {entities: [pedestrian_1, pedestrian_2], hit_geometry: true}
     name: clearance_humans
   - clearance_monitor: {entities: [obstacle]}
     name: clearance_obstacle

Three things about it:

* **It measures real geometry.** ``mj_geomDistance`` against the actual shapes, so no footprint
  radius sits between the simulator and the number — the same objection this section raises against
  proximity checks applies to a circle drawn round a base. An articulated obstacle's nearest part is
  a limb, and that is what it finds and names.
* **Collision masks are respected.** ``mj_geomDistance`` itself ignores them, so a render-only geom
  would otherwise be reported as clearance to something the robot passes straight through — a
  pedestrian model carries six of those beside fifteen solid ones. Candidates and watched geoms are
  filtered by MuJoCo's own pairing rule, on both sides.
* **It never ends a trial.** ``contact_monitor`` latches and is what a scenario fails on; this
  observes and does not. Two plugins reporting one failure by different rules is how a trial starts
  disagreeing with itself, and a clearance threshold is precisely the tunable number the contact
  oracle exists to avoid. A scenario that *wants* to stop on a near-miss reads the endpoint and
  decides — with the threshold then stated in the experiment, where it belongs.

``compute_rate_hz`` (default 200) is separate from the publish ``rate_hz`` because measuring is a
distance query per geom pair, a real share of the step budget if done every physics step, while
200 Hz resolves ~1.5 mm at walking pace — finer than anything downstream consumes. Beyond
``distmax`` the report reads that cutoff with ``saturated`` set, which says "at least this far"
rather than offering a number that looks measured.

On ROS it publishes the same report twice, because a series and a reduction are not the same
observable. ``clearance`` is the distance now, as a ``std_msgs/Float32``, and it is what a reader
plots and reduces: a running minimum follows from a recorded series while the series does not follow
from a minimum. ``clearance_report`` is the whole report — ``current``, ``minimum``, ``at_time``, ``geom``
and ``saturated`` — as the named readings of a ``diagnostic_msgs/DiagnosticStatus``, because two of
those fields are in no series at all. A distance does not say **what** it was measured to, nor
whether it is a measurement or the ``distmax`` cutoff, so an experiment grading a near miss can say
how close it came and not what it nearly hit::

   ros2 topic echo /robot/clearance_report
   # values: [{key: current, value: '1.7'}, {key: minimum, value: '0.104'},
   #          {key: at_time, value: '12.5'}, {key: geom, value: post_geom},
   #          {key: saturated, value: 'false'}]

The two flags are about different numbers. ``saturated`` says ``current`` is the cutoff; an empty
``geom`` says the same of ``minimum``, whose closest approach was set by a step that found nothing
inside ``distmax``. A trial that was never near anything therefore reports ``minimum == distmax``
naming nothing, which reads as the cutoff rather than as a plausible distance. The reduction runs
from the last reset, which is one trial: ``on_reset`` starts it again, so a repetition does not
inherit the previous one's near-miss. Neither endpoint is a verdict — the status level is always
``OK``, since what counts as too close is the experiment's threshold.

**How hard did it hit?** ``contact_impulse`` is the severity beside the verdict and the gradient.
A bit orders nothing: a brush against a doorframe and a crash into a wall are one report. This
integrates the normal force of the very same contacts at the physics step, and reports the impulse,
the peak normal force and the time spent in contact::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - contact_monitor:  {ignore: [floor], min_force: 1.0}   # did it touch?
       - clearance_monitor: {ignore: [floor], distmax: 3.0}    # how close did it come?
       - contact_impulse:  {ignore: [floor]}                   # how hard was it?

Four things about it:

* **It is integrated in the simulator because it cannot be integrated anywhere else.** A free body
  meeting a wall is in contact for tens of milliseconds -- under twenty steps at MuJoCo's default
  2 ms timestep -- so at the default 30 Hz the whole collision falls inside one publish period, and
  at 5 Hz it can fall between two samples and be published as nothing at all. No quadrature over a
  recorded series recovers an area whose samples were never taken. ``rate_hz`` therefore decides
  only how often the running total leaves the plugin, and there is no ``compute_rate_hz``: the
  samples it would decimate are the integral.
* **It counts exactly what ``contact_monitor`` counts.** One geometry rule, not two, and one
  implementation of it: both plugins resolve the same ``roqsim.contact_scope.ContactScope`` --
  every contact with exactly one side in the watched entity (a geom, or a flex the entity owns) and
  neither side in ``ignore`` / ``ignore_prefixes`` -- so they cannot disagree about which contacts
  they describe. ``contact_location`` and ``bumper`` resolve it too. Their
  ``ignore`` lists should agree for the same reason clearance's should.
* **There is no force threshold, and configuring one is refused.** ``contact_monitor``'s
  ``min_force`` rejects numerical grazing for a plugin that must answer yes or no; an integral
  needs no such number, because a weak brief contact contributes to it in proportion to how weak
  and how brief it is. That constant is what an impulse metric exists to avoid, so a block copied
  from ``contact_monitor`` is rejected rather than quietly stripped. Where the two must agree
  contact for contact, run ``contact_monitor`` at ``min_force: 0``.
* **It never ends a trial.** What counts as too hard is a threshold on this number, and thresholds
  belong in the experiment -- the same line ``clearance_monitor`` and ``energy_monitor`` draw. A
  scenario reads the endpoint, or the blackboard handle ``contact_impulse:<address>``, and decides.

``contact_time_s`` is the time a qualifying contact *existed* -- the monitor's notion of touching,
so the two never disagree -- which runs a little longer than the force did, because MuJoCo goes on
listing a pair while the geoms still overlap on the way apart. Those steps carry zero force and add
nothing to the integral.

The three totals run from the last reset: ``on_reset`` zeroes them, and so does spawning the
watched entity (``reset_on_spawn``, default true, which is ``contact_monitor``'s rule so that
neither plugin keeps a contact the other has forgotten). A trial that touched nothing reports
``impulse_ns: 0.0`` with ``peak_time: -1.0`` -- a measured zero. Over ROS 2 the endpoint publishes
``impulse_ns`` as a ``std_msgs/Float64``; the peak, the contact time and the geoms the peak was
against are read in-process.

**Is it still standing on the floor at all?** ``upright_monitor`` guards an assumption the other
observation plugins take for granted. A trial that drives something around a floor assumes
throughout that the thing is on the floor -- and when that breaks, the run does not. It keeps
producing positions, distances and clearances about a body lying on its side or airborne, all of
them plausible, none of them about the trial anyone designed::

   - spawn_model: {model: pedestrian_stand-in, motion: physics}
     name: walker
     components:
       - upright_monitor: {max_tilt_deg: 30.0, max_rise_m: 0.10}

The mechanism it catches most often is a drive force applied at a tall body's centre of mass while
friction holds its base: the two make a couple and the body tips. That is correct physics about a
model that was wrong, and fixing the model is the experiment's job -- ``roqsim_walker``'s mocap
pedestrian is the answer for pedestrians, a low centre of mass or a planar joint for anything
hand-rolled. What the substrate owes is that nobody finds out from the results.

Four things about it:

* **Both thresholds are departures, not limits.** ``max_rise_m`` is symmetric, because a body
  sinking through the floor has left the plane exactly as much as one taking off. ``max_tilt_deg``
  is the angle between the body's own +z and the world's, so yaw is invisible to it -- a pedestrian
  turning to walk back is doing what a planar trial expects.
* **The reference height is where the body settled**, taken at ``settle_s`` (default 0.5 s) rather
  than at the spawn pose. A body placed two centimetres above the floor drops onto it, and a
  monitor that called that a departure would fire on correct worlds, which is a monitor people turn
  off. The cost is half a second of blindness at the start; the verdict latches, so a body broken
  from t=0 is reported late rather than not at all, and ``settle_s: 0`` opts out.
* **It measures the pose, not the mechanism.** A mocap body cannot topple, so on a driven prop or
  a walker this stays quiet -- but their poses are *written*, by a gait, a navigation output or a
  scenario placing an entity, and a written pose can lay a body flat or sink it through the floor.
  ``xpos``/``xmat`` report that exactly as they report a fall. So one monitor serves a free body, a
  driven prop and a walker, and nothing that moves them needs to know it exists.
* **Nothing infers that an entity should be upright.** A quadruped mid-gait, a banking drone and an
  arm's wrist all leave the plane on purpose. It watches what somebody nested it under.

What a robot carries
--------------------

``payload`` adds a carried mass to one body of an entity -- a load is a property of the trial, not
of a robot family, so it is stated in the world and swept like any other factor::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - payload: {mass: 2.5}      # kg, on the entity's root body

It is a **point mass at the body's centre of mass**: mass adds, and a point mass contributes no
inertia about its own centre. An ``offset`` is refused rather than approximated -- an offset payload
shifts the centre of mass and adds a parallel-axis term, which is a different body, not a heavier
one. ``mass: 0`` leaves the model untouched, so the unloaded cell of a sweep is identical to a world
that never declared a payload. Load a body other than the root with ``body:`` (the entity's spawn
prefix is applied for you); which robot is loaded is the entry this one sits in, so there is nothing
to point with.

Where thrust is bounded this is the flight envelope rather than a detail: see
``roqsim_aerial/README.md``, which measures a quadrotor's hover collapsing at a thrust-to-weight
ratio of 1.

A range sensor that is not a scanner
------------------------------------

The small range sensors a base carries -- IR proximity, ToF, ultrasonic, a downward cliff sensor --
illuminate a narrow cone, and ``range_sensor`` models that cone as a small **grid** of rays from a
site, published as one ``LaserScan`` with the rows concatenated::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - range_sensor: {site: cliff_front_left, range_min: 0.0001, max_range: 0.15, rate_hz: 62}
         name: cliff_front_left                       # 1 ray: a cliff sensor
       - range_sensor: {site: ir_front, h_rays: 5, v_rays: 5, h_fov: 0.1745, v_fov: 0.1745,
                        range_min: 0.025, max_range: 0.2, rate_hz: 62}
         name: ir_front                               # 5x5 rays: an IR proximity sensor

* **It publishes returns, not verdicts.** A cliff detector asks whether the nearest return is
  farther than the floor should be; a proximity sensor turns the nearest return into an intensity.
  Both are the consumer's rule, applied to the grid this publishes, so a single sensor plugin serves
  every such device and nothing in the simulator encodes what a cliff is.
* **The site's** ``+x`` **is the boresight**, as for every ray sensor here. A cliff sensor is a site
  pitched at the floor: with its boresight on the floor at a known standoff, a floor return reads
  the standoff and a hole reads ``+inf`` (REP 117's no return), which is exactly the comparison a
  cliff detector makes.
* **The rest is** ``lidar``\ **'s.** Detection limits, ``too_close`` / ``no_return``, the noise
  model, the fault switch and the static mount TF are inherited rather than restated; a fan's
  ``rays`` / ``angle_*`` keys are refused, because the layout is the grid's. The endpoint's role is
  ``range`` (renamed with ``topics: {range: ...}``), leaving ``scan`` to the robot's scanner.

Injecting a physical fault
--------------------------

Some trials need something to *go wrong* at a chosen instant: a gripper that stops holding halfway
through a carry, a wheel that loses traction, a payload that changes under load. ``model_override``
makes that a property of the world rather than something scripted into whatever drives the robot ---
name a model field, name the objects, name the target value, and let the scenario switch it on::

   - model_override:
       overrides:
         - field: geom_friction
           select: [gripper_right_left_pad1, gripper_right_left_pad2,
                    gripper_right_right_pad1, gripper_right_right_pad2]
           to: 0.0
     name: grip_fault

and, for a wheel that keeps its grip only until it does not::

   - model_override:
       overrides: [{field: geom_friction, select: [wheel_left_tyre, wheel_right_tyre], to: 0.02}]
     name: traction_fault

A geom field's objects may also be named as ``bodies: [...]`` (every geom of each body's subtree)
or ``entity: <name>``, every geom of that entity taken whole -- a walker's limbs with its pelvis.

The plugin is inert until fired, so adding it changes nothing about a nominal run.

**Firing it is a service call, and the reply is the point.** Over ROS 2 the inbound endpoint is a
``std_srvs/SetBool``, so a scenario does::

   service_call(service_name: '/grip_fault/override', service_type: 'std_srvs.srv.SetBool',
                data: '{\"data\": true}', response_variable: 'fault')

and can *fail the trial* when the reply says the fault did not land — a topic publish could only be
followed by hoping. In a ROS-free stepped run the same switch is
``ctx.blackboard.require("model_override:grip_fault").set_active(True)``, which is what an ``.osc``
action calls. Severity is not on the wire: it is the configured ``to:`` value, so sweeping how
slippery the pads get is an ordinary experiment factor rather than a runtime message.

Three things to know before writing one:

* **Which side of a contact you select decides whether anything happens.** MuJoCo takes a contact's
  friction from the geom with the higher ``priority``, and at *equal* priority the element-wise
  **maximum** of the two. So a default-priority wheel written to ``0.0`` against a floor declaring
  ``1.0`` changes nothing, and overriding a carton held by pads that carry ``priority="1"`` changes
  nothing either — select the geoms that *own* the contact, or select both sides. Use
  ``roqsim scenes describe <world> --overridable 'gripper_right*'`` to see the names, their current
  friction and their priority, rather than guessing.
* **A fault that did nothing says so.** One step after the change — or after a trial begins, for
  an override configured ``active: true`` — the plugin compares the *applied* contact against what
  it asked for and reports ``landed``, ``no_effect`` (a warning, and a failed service reply) or
  ``untested`` — the last meaning nothing was touching the selected geoms, which is not a failure.
  It is published as ``override_verified`` too, because a service call leaves no trace in a rosbag
  and ``mjModel`` is in neither the bag nor the state recording.
* **A reset returns the world to the configured state**, exactly, from the values read when the
  override was applied. Without that, repetition 2 of a sweep cell would start already faulted and
  report a plausible wrong number — ``Engine.reset`` resets ``MjData`` and never touches
  ``MjModel``. An override the trial left as configured writes nothing, so a value another plugin
  set on the same rows (a ``payload``'s mass) is kept.

Not every model value can be written at runtime; ``geom_size`` and the ``opt.*`` globals are refused
by name, with the reason and with what to use instead (for the globals, ``sim.contact_override``,
which is *global* and applies *before compile* — a different tool for a different job). The full
allowlist, with what each field does and how it can silently do nothing, is in the plugin's own
``Config::`` block above and in ``roqsim scenes describe``'s ``overridable.fields``. Details and the
measurements behind each row: :ref:`architecture <92-physical-faults-impl>` §9.2. A flex's
``flex_damping``, ``flex_friction``, ``flex_solref`` and ``flex_solimp`` are rows too, selected by
flex name; its Young's modulus is not, for the reason in
:ref:`its material, as a world key <flex-material>`.

.. _deformable-bodies:

Deformable bodies
-----------------

A soft block, a sheet, a cable or a compliant pad is a MuJoCo **flex**, and roqsim has no format of
its own for one: it is written as MuJoCo's ``<flexcomp>`` in whichever MJCF owns it, and roqsim
reads what that compiled into. This topic says where a flex can be written, what roqsim does for
it, and what MuJoCo does with it that a world author has to know. Its snippets are two small
models -- a soft block as a prop, and a pad as an arm's tool -- and a world that places both.

Writing one
~~~~~~~~~~~

A 50 mm block of soft silicone is one ``<flexcomp>``, here in a model file ``block.xml`` of its
own::

   <mujoco>
     <worldbody>
       <body name="block">
         <flexcomp name="block" type="grid" dim="3" count="5 5 5"
                   spacing="0.0125 0.0125 0.0125" pos="0 0 0.027" mass="0.14" radius="0.002">
           <edge equality="false"/>
           <elasticity young="1e5" poisson="0.45" damping="0.001"/>
           <contact solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2" friction="0.9" priority="1"
                    selfcollide="none"/>
         </flexcomp>
       </body>
     </worldbody>
   </mujoco>

What each value does, with the reason for the choice, is in the rest of this topic: a 5 x 5 x 5
grid is 125 vertices; ``young`` and ``poisson`` are the material, which a world can restate
(``flex_material``, below); ``damping`` is sized for a 1 ms step (numerical damping, below); the
contact is stiffer than MuJoCo's default and carries a ``priority`` so that it is the one that runs
(light vertices sink, and contact parameters mix, below); ``radius`` is the collision shell around
each vertex, and the grid is raised by it so that the shell's bottom rests at the model's origin.

A flex can be written in four places, and roqsim treats all four alike:

* **an asset** placed with ``spawn_model`` -- a prop, like the block;
* **an end effector** mounted with ``spawn_arm``'s ``end_effector:`` -- a tool, its vertices pinned
  (``<pin>``) to a body of the tool model, like the pad below;
* **the world MJCF** that ``sim.world`` names, compiled before any plugin builds;
* **a plugin's** ``build``, which adds it to the spec like any other element.

MuJoCo expands a ``<flexcomp>`` into bodies on three slide joints each, which carry the vertices,
and the ``dof`` attribute decides how many there are:

* ``full`` (the default): every vertex is a body -- 375 degrees of freedom for the block;
* ``trilinear``: 8 nodes carry the flex and every vertex is interpolated from them (24);
* ``quadratic``: 27 nodes (81).

The two reduced modes collide a flex with itself only between elements that are neither in the
same grid cell nor in neighbouring ones. A solid block cannot fold onto itself anyway, so the
examples state ``selfcollide="none"``, which spares those tests. ``roqsim check`` computes a flex's
modes up to 2400 degrees of freedom and suggests a reduced mode above that; the web replay draws a ``quadratic`` flex approximately (below).

**Elasticity is integrated on a solid, a rope and an elastic shell.** ``young`` acts on a ``dim=3``
flex, on a ``dim=1`` rope, which it makes bend and, through ``poisson`` (or ``shear``), twist, and on
a ``dim=2`` flex whose ``elastic2d`` is not ``none``. On a shell left at ``elastic2d="none"`` (the
default) it changes nothing, and ``flex_material`` refuses a modulus it would not read. An elastic
rope gets a twist body and hinge joint per edge (``<name>_twist_<i>``) while MuJoCo parses the
``<flexcomp>``, which adds to ``nq`` and ``nv``; so a rope is made elastic in its MJCF, and
``flex_material`` only restates its modulus. Its bending is integrated by ``discrete``, ``euler``
and ``rk4``, never ``implicitfast``. A rope can be made stiff along its length with ``<edge
stiffness>`` instead, which every integrator but ``discrete`` runs (``roqsim.flex``, rule 2).

A mesh or gmsh ``<flexcomp>`` reads its ``file`` while MuJoCo parses the model, relative to the
model's own folder and ``<compiler meshdir>``; keep that file beside the model, since the
directories a manifest borrows through ``assets:`` are not searched for it.

What roqsim does for it
~~~~~~~~~~~~~~~~~~~~~~~

**The integrator, and what it refuses.** ``sim.integrator: auto`` (the default) resolves after
every plugin has built, so it sees a flex from any of the four places: to ``discrete`` for a flex
whose elasticity MuJoCo integrates or that has passive contact, and to ``implicitfast`` otherwise.
Before compile, roqsim refuses what such a flex cannot run under, naming the key to change:

* a stated ``implicit`` or ``implicitfast`` (and, for passive contact, anything but ``discrete``);
* ``sim.solver: pgs`` or ``sim.noslip_iterations`` above 0 -- MuJoCo supports neither with such a
  flex under ``discrete``; ``newton`` (the default) and ``cg`` work;
* a flex declared in a mocap body. A mocap body moves by having its frame replaced, which applies
  no acceleration, so the flex would be carried rigidly and never deform. Declare it in a body that
  follows the target through a weld, or on an arm's end effector.

The rules, and the MuJoCo version they were measured on, are :mod:`roqsim.flex`'s; where they sit
among the solver options is in :doc:`architecture` (§4, "Solver options").

**A prop.** ``spawn_model`` places a model with a ``<flexcomp>`` like any other, and adds what the
prop needs around it:

* **Who owns the pose.** A model whose root body holds nothing but free flexes is its vertices:
  ``motion: physics`` adds no free joint, since every vertex already has its own, and a reset puts
  each back where the model declared it (so ``SetEntityState`` has no ``base_joint`` to re-seat).
  ``static`` and ``driven`` are refused for a flex nothing is pinned to -- welding the root would
  hold none of it; ``<pin>`` the vertices that should be held. A flex pinned to a rigid body rides
  that body's pose, whichever ``motion`` it has: the pad below, spawned ``static``, is a mat welded
  where it is placed.
* **A** ``<flexcomp>`` **under** ``<worldbody>`` is moved into a body named after the file, so the
  prop has a root, and a vertex it pins to the world is pinned there (MuJoCo's attach would leave
  it pinned to the world, wherever the prop is placed).
* **scale, mass, friction** reach the flex: its vertices and collision radius scale with the prop,
  ``mass`` sets the total over the root's geoms and the vertex bodies, and ``friction`` is written to
  the flex, where its contacts combine it with the other side's by priority (below).
* **Presence** hides a flex with its entity -- no contacts, not drawn, held still -- and the entity
  lists its flexes in ``meta["flexes"]``.

**A tool.** ``spawn_arm``'s ``end_effector:`` mounts a model with a ``<flexcomp>`` pinned to one of
its bodies, or written under its ``<worldbody>`` (moved into a body named after the file, so its
pins hold on the mount). A 40 x 40 x 12 mm rubber pad on a rigid backing plate, ``pad.xml``, whose
bottom vertex layer is pinned to the plate::

   <mujoco>
     <worldbody>
       <body name="pad">
         <geom name="plate" type="box" size="0.025 0.025 0.004" pos="0 0 0.004" mass="0.05"/>
         <flexcomp name="pad" type="grid" dim="3" count="5 5 3" spacing="0.01 0.01 0.006"
                   pos="0 0 0.0155" mass="0.02" radius="0.001">
           <pin gridrange="0 0 0 4 4 0"/>
           <edge equality="false"/>
           <elasticity young="2e5" poisson="0.4" damping="0.001"/>
           <contact solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2" friction="0.9" priority="1"
                    selfcollide="none"/>
         </flexcomp>
       </body>
     </worldbody>
   </mujoco>

The plate is the model's root, so it is what the mount welds, and the pad faces away from the
mounting site along its +z. The pinned layer sits half a millimetre more than the radius clear of
the plate: an element holding a pinned vertex has that radius as its collision shell, and at
exactly one radius it grazes the plate as the pad deforms. The vertices are not
gravity-compensated: the arm holds its pose and the pad hangs under its own weight, as a real one on
a still arm does. The tool is welded at the site the arm's manifest declares for one
(``end_effector: {site: ...}``), and a world's own ``end_effector.site`` wins over it. Where the arm
has a force/torque cut, that site is below it: the UR5e declares ``tool_site``, the outer face of
its adapter stack below ``fts_site``, while its bare ``attachment_site`` is on the flange beside the
stack, where a sensor at ``fts_site`` reads none of the tool. ``force_torque`` refuses a sensor on an
arm whose mounted tool is outside the subtree it reads.

.. _flex-material:

**Its material, as a world key.** What an experiment on a flex varies is its material, and a value
that lives only in the MJCF that declares the flex cannot be a campaign factor. ``flex_material``
states it in the world instead. A world that mounts the pad on a UR5e and drops the block in front
of it, with the block's modulus a world key (model paths resolve beside the world file)::

   sim:
     timestep: 0.001

   components:
     - spawn_arm:
         model: ur5e
         prefix: ur5e_
         pose: {position: {x: -0.25}, orientation: {yaw: 3.14159265}}
         home: [-0.0671, -1.3800, 2.0314, -2.2222, -1.5708, -0.0671]
         end_effector: {model: pad.xml}
       name: ur5e
     - spawn_model:
         model: block.xml
         pose: {position: {x: 0.25, y: 0.1, z: 0.05}}
         motion: physics
       name: block
     - flex_material:
         flex: block
         young: 1.0e+5
         poisson: 0.45
       name: block_material

Each key is then a sweep axis: ``--set components.block_material.young=2.0e+5``, or a campaign's
parameter variation over ``components.block_material.young``. Four things to know:

* **It works on the spec, before compile, because it has to.** MuJoCo bakes ``young`` and
  ``poisson`` into the compiled element stiffness and keeps neither, so there is no model field a
  run-time write could reach -- which is why the modulus is a build-time component and not a
  ``model_override`` row. The contact values and the damping are compiled fields; setting them here
  keeps one material in one block, and ``model_override`` can still change the four live ones
  (``flex_damping``, ``flex_friction``, ``flex_solref``, ``flex_solimp``) during a run.
* **The flex is named as it compiles**, with the prefix of the model that brought it in -- the pad
  on the arm above is ``ur5e_pad``. A name that matches nothing is refused with the list of the
  model's flexes, so the first run tells you the right one. Plugins build in YAML order, so it is
  declared after the component that brings the flex in -- the spawn, or the arm whose
  ``end_effector`` carries it.
* **A key the flex would not read is refused**: a modulus on a shell left at ``elastic2d: none``
  or on a rigid flex would run exactly as without it, and one on a rope its MJCF leaves inelastic
  would bend it but never twist it (the rope gets its twist joints while MuJoCo parses it, above). ``elastic2d`` and
  ``thickness`` can be set in the same block, so a shell can be made elastic here, and a flex made
  elastic here is integrated under ``discrete`` when ``sim.integrator`` is ``auto``.
* **Write an exponent as** ``5.0e+5``: the world is YAML 1.1, which reads ``5e5`` as a string --
  refused, with that fix.

The material's rules, and the MuJoCo version they were measured on, are in
:mod:`roqsim.plugins._flex_material`.

**Contacts are the flex's.** A contact with a flex carries ``geom = -1`` on the flex's side and the
flex in ``contact.flex``. ``contact_monitor``, ``contact_impulse`` and ``contact_location`` read that
side as the flex and attribute it to the entity that owns it (see *Navigation: detecting a
collision*); ``roqsim check``'s interpenetration findings name it as ``flex '<name>'``.
``contact_pair_override`` refuses a flex side, because a ``<pair>`` names two geoms and MuJoCo has
none for a flex: a flex's contact is set on the flex (below). ``force_torque`` adds every flex contact
with one side inside the subtree it senses to its reading (:class:`roqsim.flex.FlexContactWrench`),
so a sensor at ``fts_site`` on the arm above reads what the pad touches as well as the pad's
weight.

**roqsim check explains each flex**, from the compiled model and before any step. On the world
above, its flex lines::

   WARN  [flex-timestep] flex 'ur5e_pad': mode 1 (134 Hz) is under-resolved by the timestep (omega * timestep = 0.85, above 0.3), and so are modes 2 and 3; the damping ratio and frequency reported for them are not the ones that run: the discrete integrator distorts their dynamics, damping them less and ringing them slower than stated
         hint: set sim.timestep <= 0.000331 s to bring omega * timestep to 0.3 or below for every reported mode, or lower the frequencies with a softer material (omega scales with the square root of <elasticity young>)
   WARN  [flex-timestep] flex 'block': mode 3 (54.9 Hz) is under-resolved by the timestep (omega * timestep = 0.34, above 0.3); the damping ratio and frequency reported for it are not the ones that run: the discrete integrator distorts its dynamics, damping it less and ringing it slower than stated
         hint: set sim.timestep <= 0.000869 s to bring omega * timestep to 0.3 or below for every reported mode, or lower the frequencies with a softer material (omega scales with the square root of <elasticity young>)

   model: 186 bodies, 38 geoms, 531 joints, 6 actuators, 0 sensors, 1 cameras
          timestep 0.001s, integrator discrete (auto: flex 'ur5e_pad' (elasticity), flex 'block' (elasticity))

   flexes (2):
     ur5e_pad  dim 3, 75 vertices, 192 elements, dof full, 25 pinned, on ur5e_pad (entity ur5e); elastic, no passive contact
          modes 134*, 139*, 144* Hz; damping ratio 0.845*, 0.874*, 0.906* at damping 0.001 s (numerical share 50% at timestep 0.001 s)
          * under-resolved (omega * timestep above 0.3): a run damps and rings a starred mode differently -- see the flex-timestep warning
          contact solref 0.004 1 (flex), floor 0.00100504 s
     block  dim 3, 125 vertices, 384 elements, dof full, 0 pinned, on block (entity block); elastic, no passive contact
          modes 41.7, 41.7, 54.9* Hz; damping ratio 0.262, 0.262, 0.345* at damping 0.001 s (numerical share 50% at timestep 0.001 s)
          * under-resolved (omega * timestep above 0.3): a run damps and rings a starred mode differently -- see the flex-timestep warning
          contact solref 0.004 1 (flex), floor 0.00100504 s

The integrator line says ``auto`` chose ``discrete`` and which flexes decided it. Each flex's first
line is what it compiled into -- its pinned vertices, the body it is declared in and the entity that
owns it; the second is its lowest elastic modes with everything else held, and the damping ratio
each rings down with (the numerical-damping rule below); the last is its own contact ``solref``
against the floor MuJoCo holds it to under this integrator (the ``solref`` floor, below: here
``0.001 * sqrt(0.99) / 0.99`` at the flexes' ``solimp`` of 0.95 0.99 and damping ratio 1). A starred
mode is one the timestep under-resolves (``omega * timestep`` above 0.3, the resolution limit
below): its frequency and damping ratio are not the ones that run, the footnote line under the modes
says so, and ``flex-timestep`` warns, with the ``sim.timestep`` that resolves every reported mode as
its hint. Here the pad's three modes and the block's third are starred at the 1 ms step. At the
default 2 ms step the same world also warns ``flex-damping``, because the integrator's share of the
damping passes half::

   WARN  [flex-damping] flex 'block': numerical damping is 67% of its damping (zeta_1 = 0.393, of which 0.262 is the discrete integrator's timestep * omega / 2), so its ringing changes with sim.timestep
         hint: set sim.timestep <= 0.001 s (the flex's damping) to keep the integrator's share at most half, or raise <elasticity damping>

(and the same for the pad, with every mode of both starred). The three flex warnings are
``flex-damping``, ``flex-timestep`` and ``flex-solref`` (a contact time constant below the floor);
none makes the check fail. In ``--json`` each mode carries ``omega_dt`` and ``resolved``, and each
flex its ``max_timestep_resolved``; :doc:`quickstart` describes the report and its ``--json`` form.

**Replay and recording.** ``roqsim export web`` draws each flex as a skin whose bones are the
bodies its vertices follow (:mod:`roqsim.flex_skin`), so a replay deforms it from the run capture's
pose tracks with no flex-specific code. A ``quadratic`` flex is drawn from the four nodes that weigh
most for each vertex, where MuJoCo uses nine: exact at rest and under affine deformation,
approximate where the flex curves between nodes, and the export warns. ``sim_poses.csv`` leaves out
the vertex bodies (the run log names each flex left out); the recording and the run capture keep
them.

What MuJoCo does with it
~~~~~~~~~~~~~~~~~~~~~~~~

Each of these was measured on MuJoCo 4.0.0, the version range the packages pin, and "the block"
and "the pad" are the two models above.

**Numerical damping under** ``discrete``. The integrator damps each elastic mode as if the stated
``<elasticity damping>`` were one timestep larger: mode *i* rings down with damping ratio ``(damping
+ timestep) * omega_i / 2``, of which ``timestep * omega_i / 2`` is the integrator's. With no stated
damping all of it is numerical, and changes with ``sim.timestep``; the integrator's share is at most
half exactly when ``sim.timestep`` is at or below the damping. The relation, and the frequency the
check reports, hold while the timestep resolves the mode. As ``omega * timestep`` grows, the
integrator damps the mode less and rings it slower than reported. Measured on a pinned block's first
mode, read from its ring-down with the damping one timestep, the damping ratio falls short by 0.5 %
at ``omega * timestep`` 0.1, 2 % at 0.2, 4.4 % at 0.3, 11 % at 0.5 and 23 % at 0.85, and the
frequency by 0.5 %, 1.8 %, 3.8 %, 9 % and 20 %; at a fixed ``omega * timestep`` the shortfall grows
with the damping ratio. On the block's first mode, at its own damping, the reported ratio held
within 1 % at ``omega * timestep`` 0.13 and 3 % at 0.26, and 0.9 of it rang at 0.52. The pad's first
mode is 134 Hz, so at a 1 ms step ``omega * timestep`` is 0.85: ``roqsim check`` reports a damping
ratio of 0.85, and a ring-down measures 0.65: a stiff, light flex at a coarse step is less damped
than reported. ``roqsim check`` therefore takes 0.3 as the resolution limit -- at or below it, a
mode damped at a ratio up to 0.3 rings within 5 % of both figures -- and stars and warns about
(``flex-timestep``) every reported mode above it. Only the reported modes are judged; a flex's
higher modes ring faster still. A coarser grid does not lower the lowest modes; a softer material
does, ``omega`` scaling with the square root of ``young``.

**The** ``solref`` **floor.** With ``refsafe`` enabled (MuJoCo's default) a contact whose time
constant is shorter than the step can resolve is silently held to a floor, and the integrator
decides how. Under ``euler``, ``rk4``, ``implicit`` and ``implicitfast`` the time constant itself is
raised to **two** timesteps: measured with a sphere resting on a plane at a 1 ms step, 0.5, 1 and 2
ms rest identically. Under ``discrete`` the time constant is left alone and the contact's
*stiffness* is capped at what the step can resolve, damping ratio kept -- as a time constant,
``timestep * sqrt(I) / (solimp[1] * dampratio)`` with ``I`` the impedance at the contact's depth,
which is about **1.03** timesteps at MuJoCo's default ``solimp`` and a damping ratio of 1, and
halves when the damping ratio doubles: measured the same way, 0.5 and 1 ms rest at the same depth
and 2 ms deeper. With ``refsafe`` disabled there is no floor. :func:`roqsim.solref.solref_floor` is
the one statement of the rule; ``roqsim check`` prints each flex's floor beside its ``solref`` and
warns (``flex-solref``) when the ``solref`` is below it, and ``sim.contact_override`` refuses a time
constant below the same floor.

**Light vertices sink.** MuJoCo scales a contact's softness to the mass of the body it acts on: the
depth at rest depends on the load the contact carries relative to that mass, not on the load
alone. A flex's bottom vertex is a light body carrying the weight of the column above it. Measured:
the block at MuJoCo's default contact (``solref`` 0.02 s, ``solimp`` 0.9 0.95) sinks its bottom
vertices 0.8 mm into a plane, seven times as deep as a rigid box of the same weight; the depth grew
with the vertex layers stacked above (0.6, 0.7, 1.0 and 1.8 mm for 2, 3, 5 and 9 layers of a
50 mm block) and did not change with the block's total mass (0.15 kg and 1.5 kg sank alike). The
block's own stiffer ``solref``/``solimp``, made the contact's own by ``priority`` (next), brings it
to 0.03 mm.

**Contact parameters mix, unless a priority decides.** At equal ``priority`` MuJoCo averages the
two sides' ``solref`` and ``solimp`` (weighted by ``solmix``, equal by default) and takes the larger
friction; the side with the higher ``priority`` gives all three outright. Measured with the block on
a plane left at the defaults: at equal priority its 0.004 s ran as 0.012 s and its friction 0.3 as
the plane's 0.9; at ``priority="1"`` both were its own. Two flexes of equal priority, such as the
block and the pad, average each other's. No ``<pair>`` can name a flex, so the flex's own
``<contact>`` with a ``priority`` is the one place to set a flex's contact. ``roqsim check``'s
``contact solref`` line and floor check read the flex's own value, not the mixed one.

**Friction is soft, so a sustained load creeps.** MuJoCo's friction is a soft constraint: a
tangential load held below the Coulomb limit slides slowly rather than not at all, and a flex's many
light contacts show it. Measured with the block on a plane tilted below its friction angle
(friction 0.9): at 15 degrees it crept 2.3 mm/s, at 30 degrees 9 mm/s, at MuJoCo's defaults
(``impratio`` 1, pyramidal cone). ``sim.impratio: 10`` cut both tenfold, and an elliptic cone
(``sim.cone: elliptic``) with it by another factor of two. A press is enough to show it: the block
on a table, pressed from above by the pad on a UR5e whose stalled position servos are not exactly
vertical, is loaded sideways at 2 to 9 % of the normal load, and at the defaults it walks 24 mm
across the table in three seconds; with both settings, 3.5 mm, at about three times the cost of a
step, and either alone leaves 16 to 17 mm. A world that holds a flex under a sustained load should
state both. ``noslip_iterations``, the solver's own slip removal, is refused with such a flex under
``discrete``.

**MuJoCo's site force sensor sees a flex's weight but none of its contacts.** A contact with a flex acts
on its vertices and is not among the external forces MuJoCo's site force/torque sensor accounts
for. Measured: a rigid probe pressed into a block reads its weight minus the contact force against
a rigid block, and its weight alone against a flex block that pushes back with 4.8 N. Everything
else a flex does reaches the sensor -- its weight, its elastic reaction at rest and in motion, a
force applied to a vertex. That is the measurement behind ``force_torque``'s correction
(:mod:`roqsim_sensors.plugins.force_torque`, "A flex's contacts are added to the reading").

**Where a flex touches.** A contact names the flex's side by ``contact.flex`` and then either a
vertex (``contact.vert``) or an element (``contact.elem``), never both. Measured on the block:
against a plane every contact names a vertex (``vert >= 0``, ``elem == -1``); against a box, such as
a table top, and against another flex every contact names an element (``vert == -1``,
``elem >= 0``) -- a tetrahedron, whose four vertices include interior ones. So "which vertices are in
contact" is not read off the contact list: take the flex's surface vertices within its collision
radius (plus the contact's margin) of the other body, or near each ``contact.pos``.
``model.flex_elem`` lists an element's vertices.

**A stiff flex can leave the solve under-converged, and MuJoCo says so.** When a stiff flex meets a
contact, MuJoCo may print ``Flex stiffness is too ill-conditioned for the effective-metric block
preconditioner`` and ``Inertia matrix is too close to singular``, and carries on; roqsim does not
intercept either. With the pad pressing the block, the block prints them as the pad lands from
``young: 2.0e+5`` at a 1 ms step, and from ``5.0e+5`` even at 0.5 ms. A warned run at 2e5 Pa and
1 ms matched the same run at 0.5 ms, which printed nothing, within 1 % in the block's deflection and
2 % in the contact force. To trust a run that printed it, halve ``sim.timestep`` and compare.

How a world looks: baked lighting
---------------------------------

``baked_lighting`` (core) draws a world's static geometry with light path-traced once by Blender's
Cycles -- bounced light, soft contact shadows, ambient occlusion -- where the classic renderer alone
gives flat walls and hard shadows. Turn it on with ``- baked_lighting: {}`` and bake once with ``roqsim
bake <world>``; a world whose bake is missing or stale loads unbaked and says so, recorded with the run.
It acts in ``build_late``, so it sees the world however it was built. :doc:`baked_lighting` has the
keys, the costs and what is baked.

Perception ground truth
-----------------------

Two plugins answer two different questions about the same objects, and an experiment usually wants
one of them, not both. ``object_detector`` reports an object's POSE in the robot's frame -- what a
manipulation stack consumes, and what a real pose estimator would output. ``segmentation_camera``
reports which PIXELS an object covers -- what an IoU, a mask AP or a training set is computed from::

   components:
     - spawn_robot: {model: turtlebot4}
       name: robot
       components:
         - segmentation_camera:
             camera: oakd_oakd_rgb      # the OAK-D's camera, behind its mount's `oakd_` prefix
             classes:
               - {class_id: 1, name: parcel, bodies: ["graspable_*"]}
               - {class_id: 2, name: person, entities: [walker_1]}
               - {class_id: 3, name: shelf_board, geoms: ["board_*"]}
             instances: true

That publishes a ``mono8`` class image, a ``16UC1`` instance image and a
``vision_msgs/Detection2DArray`` of tight boxes, all off one render through the named MJCF camera.

**Three selectors, because a label does not always follow a body.** ``bodies`` labels everything a
body carries, and ``entities`` everything an entity is -- each of its root bodies with its subtree,
so a walker's limbs are labelled with its pelvis, as one instance -- what a parcel or a pedestrian
is.
``geoms`` labels named geoms directly, which is what the *parts* of a procedural prop are: a
``shelf`` compiles to one body carrying its boards and its legs as separate geoms, and a
``workbench`` its top and its frame, so a body-granular vocabulary can only call the whole thing
one class. An experiment measuring whether a mapper separates a surface from its support needs
them named apart. ``roqsim scenes describe <world> --overridable '*'`` lists the geom names a
world carries, which is where a prop's parts appear — the same listing ``model_override``'s
``select:`` is written against, so this is not a second naming scheme to learn. Selectors compose
within a class and across classes, first match wins in declaration order, and a geom takes the
instance of the body it sits in — so two boards of one rack are one instance of ``shelf_board``,
which is what an instance image of a rack should say.

Three properties are worth knowing before a metric is built on it. Boxes measure the **visible**
extent, because that is the only extent derivable from a mask and the only one a detector could have
produced -- an occluded object shrinks and, below ``min_pixels``, is not reported at all. Instance ids
are **body ids**, so they are stable across frames and runs rather than depending on the order things
were seen in; they are correspondingly not contiguous, which is why the detections name them.
And class id **0 is background**: a declared class with id 0 would be indistinguishable from an
unlabelled geom, so it is refused at load.

.. _paths:

Paths: endpoints and frames
---------------------------

Everything a world offers by name is addressed by one grammar, a path ``<component>/<name>``
(:mod:`roqsim.paths`). The leading segments are the address of a component -- its world entry's
dotted address, dots as slashes, so ``tb4.oakd`` is ``tb4/oakd`` -- as deep as they name one; the
last segment, or the rest, is a name that component offers:

* **An endpoint** of the plugin it names: ``tb4/diff_drive/cmd_vel``, ``ur5e/force_torque/tare``
  (:doc:`control`). An endpoint is also named by the entity that owns it and its name
  (``entity_call(entity: 'ur5e', command: 'force_torque/tare')``) where that entity has one of that
  name.
* **A frame** of the entity it names: one of its bodies, its sites, the frames its ``frames:`` block
  declares, or a device's frame chain, each named as TF shows it, without the model prefix:
  ``tb4/base_link``, ``tb4/mouse``, ``tb4/oakd_camera_bracket``,
  ``tb4/oakd/oakd_rgb_camera_optical_frame``, ``ur5e/tool_site``. The entity's path alone,
  ``tb4``, is its root: the pose of the entity itself. Its cameras are frames too
  (``tb4/oakd/oakd_rgb``), and a :class:`roqsim.frames.Frame` says it is one (``is_camera``), so a
  consumer can read its intrinsics. A camera's frame is MuJoCo's: it looks along -z with +y up, not
  along +z with +y down as an optical frame does.
* **A frame no entity owns**: a named body, site or camera of the world's own MJCF, by its MuJoCo
  name alone: ``gantry``, ``gantry_cam``. Its pose is always there, read from the physics state.

The caller says which kind it wants, so an endpoint and a frame of one name never collide. Within a
kind, a path that names two things -- a body and a site of one name, or an unowned body spelt as an
entity's path -- is refused naming both, and an unknown path is refused with the nearest known one
and what its component offers. In a plugin nested under an entity, a frame path is relative to that
entity: ``.`` is the entity itself, and a leading ``/`` starts at the top of the world, where an
unowned frame is (``/gantry``). A plugin resolves one with
:func:`roqsim.frames.resolve_frame` and reads its pose with :func:`roqsim.frames.frame_pose`, which
takes both from the core pose data: an entity's root from its pose endpoint
``sim/entities/<name>/pose``, a body from ``data.xpos``/``xquat``, a site from
``site_xpos``/``xmat``, a camera from ``cam_xpos``/``cam_xmat``. ``roqsim scenes describe
--body-tree`` shows each body's, site's and camera's path as its ``frame``.

Publishing true poses (``pose_publisher``)
------------------------------------------

A ROS stack that reads simulator ground truth off a topic -- a vendor simulator's adapter that turns
true poses into an optical-flow reading or a dock's infrared field -- gets it from ``pose_publisher``,
the counterpart of Gazebo's ``PosePublisher``. Each entry names a frame by its path, and optionally
the frame it is relative to and the child name it goes out under::

   components:
     - spawn_robot: {model: turtlebot3_waffle}
       name: robot
     - pose_publisher:
         poses:
           - {frame: robot}                                     # map -> robot
           - {frame: robot/lds01/base_scan, relative_to: robot/base_link, child: lidar}
         rate_hz: 30
         topics: {poses: ground_truth}

Every pose is one endpoint, ``poses/<child>``, carrying a :class:`~roqsim.types.Transform` from the
``relative_to`` frame's TF name (``world_frame``, default ``map``, for the world) to the child; all
go out on the one topic, and ROS carries each as a one-transform ``tf2_msgs/TFMessage``. ``lazy:
true`` skips the reads while nobody subscribes. The TurtleBot 4's manifest and the Create 3 world's
dock carry one each for the Create 3 stack (:doc:`create3_stack`). An analysis does not need it: the
recording holds every body's true pose (:doc:`ground_truth`).

What a run cost
---------------

``energy_monitor`` is the observation plugin that watches effort rather than geometry: it meters the
actuators that move a robot and integrates their mechanical power, so "energy per metre", "how far on
a charge" and "which planner is cheaper" become numbers a run produces rather than numbers an
analysis fits::

   components:
     - spawn_robot: {model: turtlebot4}
       name: robot
       components:
         - energy_monitor: {efficiency: 0.72, idle_w: 8.0, capacity_wh: 26.0, voltage: 14.4}

The split between measurement and assumption is explicit, and the defaults assume nothing.
``force * velocity`` per actuator is measured, every step, at the physics rate -- reconstructed from
a recording afterwards it would be sampled at the recording's rate and need a drivetrain model to
turn poses back into effort, which is a fitted constant between the simulator and the result.
``efficiency``, ``idle_w``, ``resistive_w_per_nm2`` and ``regenerative`` are the platform's own
numbers; unset, the plugin reports mechanical work and nothing else. A state of charge exists only
where a ``capacity_wh`` was given -- without one the fraction is reported as *unknown* rather than as
a full battery. Every one of those defaults is what an absent key means, so a misspelt one would
report an energy figure that looks measured and assumes nothing: the plugin's keys are declared in
its schema, so ``resistive_w_per_nm`` is refused with the key it meant.

The per-actuator split is what makes the number usable on an arm. Each actuator's ``force *
velocity`` is sorted into driving and driven *before* the sum, so one joint descending under gravity
cannot pay for another one lifting -- netted first, an arm changing pose reports as free. Negative
mechanical power is dropped rather than billed, because a non-regenerative drive dissipates the
load's energy instead of drawing it from the pack::

   components:
     - spawn_arm: {model: ur5e}
       name: arm
       components:
         - energy_monitor: {efficiency: 0.85, idle_w: 35.0, resistive_w_per_nm2: 0.012}

The torque metered is the one a real drive supplies: the actuator's own force **plus its share of
the gravity-compensation force**. MuJoCo adds a compensated joint's gravity term to
``qfrc_actuator`` after the actuator's own force is computed, so ``actuator_force`` reads exactly zero
on a joint holding a payload against gravity -- and since every
position- and impedance-driven arm is compensated, metering it alone would report an arm that is free
to hold a load up and free to lift one. It is the same quantity ``arm_controller`` reports as a
joint's effort, and for the same reason. Under ``control: effort``, where nothing is compensated
because supplying the gravity term is the controller's job, the share is zero and nothing changes.

``resistive_w_per_nm2`` is the term a manipulator needs and a mobile base can usually ignore: the
``k`` in ``k * tau^2``, the winding loss. A motor torque is a motor current, so it is the one term
that survives a standstill -- an arm holding a payload against gravity has exactly zero mechanical
power and still dissipates ``I^2 R``, which on a slow trial is often the larger part of the bill. One
number covers a machine whose motors are one class; a mapping of actuator name to coefficient gives a
shoulder and a wrist their own, and an actuator the mapping omits contributes nothing. Beside the
joules the report carries ``torque_integral_nms``, the integral of the summed absolute actuator
forces -- the effort metric a paper falls back on where its platform's electrical constants are not
published, accumulated here at the physics rate rather than at whatever rate ``/joint_states`` was
published at.

Which actuators count is derived by default (``actuators:`` narrows it to named ones): every
actuator driving a body of the robot's kinematic subtree, so a world's other machines are not on
this robot's bill and a model that gains a joint does not need the world edited. An entity with no
actuators is an error, because a meter reading zero forever looks exactly like a robot that costs
nothing to drive.

**It reports; it does not intervene.** A depleted battery latches and is published; the robot keeps
driving. Ending a trial is the experiment's decision, the same line ``contact_monitor`` draws about a
collision -- a scenario reads the endpoint and stops the run itself.

Where a step's time goes
------------------------

``roqsim sim --profile`` reports what the physics step costs as a whole, beside each plugin's hooks.
``step_timers`` splits that step into MuJoCo's own stages -- ``POSITION`` (kinematics, inertia,
collision broad and narrow phase, constraint assembly and projection), ``VELOCITY``, ``ACTUATION``,
``CONSTRAINT`` (the solver) and ``ADVANCE`` (the integrator) -- which is what tells a contact-heavy
scene, a flex and a long chain apart when each is slow for its own reason. MuJoCo keeps that split
in ``mjData.timer`` but fills it only while a time callback is installed; the plugin installs one at
``configure`` and removes it at ``shutdown``, and refuses to start if something else in the process
already installed one. The callback only reads a clock, so the trajectory is the same with or
without it.

It is a measurement mode, so a world carries it switched off with the entry-level ``enabled: false``
sibling and a run that wants the split turns it on (``--set components.step_timers.enabled=true``,
or an override)::

   components:
     - step_timers: {every_s: 0.05, path: step_timers.csv}
       name: step_timers
       enabled: false

Every ``every_s`` of simulated time it appends a row: ``t``, ``run``, ``wall_s`` (since
``configure``), then each timer's cumulative ``<timer>_us`` and ``<timer>_n`` (``step_us``,
``forward_us``, ``pos_collision_us``, ...), with a final row at shutdown. A relative ``path`` lands
in the run's output directory (``RUN_OUTPUT_DIR``, then ``OUTPUT_DIR``, then the working directory),
the way ``roqsim sim`` anchors its recording. Values are cumulative and a reset zeroes them, so a
window's share is the difference of two rows of one run. Forward dynamics outside the timed
sub-stages -- for a flex under a discrete integrator, the smooth-acceleration solve -- shows as
``FORWARD`` minus its children; a step taken in two halves (a mechanism whose weight the engine
routes through a moving base) records no ``FORWARD``. ``wall_s`` minus ``step_us`` is the time no
MuJoCo timer covers: the plugins, the recorder and the loop.

Ground that is not flat
-----------------------

Without it everything a robot can stand on here is a plane, while four of the ported platforms --
Spot, the Husky, the Jackal, the Warthog -- are outdoor machines whose papers are about what happens
when it is not. ``heightfield`` is MuJoCo's own height field wired into a world::

   components:
     - heightfield: {size: [40, 40], height: 2.5, resolution: 128, seed: 3}
     - spawn_robot: {model: husky_a200, pose: {position: {x: 0, y: 0}}}
       name: robot

It provides the ground (``provides_world``), so ``sim.world`` is not also built underneath it -- a
floor through the hills is what that would mean. Elevation comes from one of three places and is
normalised the same way regardless: generated fractal noise (reproducible from ``seed``, so two cells
of a campaign share their hills), a ``.npy`` array, or a greyscale ``.png``/``.tif`` read at its own
bit depth. A GeoTIFF is converted by the tools that own reprojection --
``gdal_translate -ot UInt16 -scale dem.tif dem.png`` -- rather than by a simulator pretending to know
about coordinate systems.

The vertical scale is stated in metres (``height:``), never inferred from the file: an image has no
unit, and a guessed one would put a made-up gradient under every result. It is also the natural
campaign factor -- "the same hills, half as steep" is one number.

``roqsim sim roqsim_mobile:warthog_terrain_demo`` is this with a robot on it: 2.5 m of relief over
24 m, which the skid-steer climbs at up to 23 deg of pitch. It also shows the one coupling a terrain
world has to get right -- ``spawn_robot`` keeps the model's rest height, measured against flat ground
at z=0, so the spawn belongs at the terrain's lowest sample or the robot starts inside a hill. The
demo picks a seed whose minimum is the grid centre and pins that in a test, because a seed changed
without moving the spawn looks like a world that simply throws its robot.

Contact is against the field's triangles, so the sample spacing is the resolution of every wheel and
foot interaction: 128 samples over 40 m is a 31 cm grid, which a 10 cm wheel rides as facets. Raise
``resolution`` for a small rough patch rather than a large smooth one; the cost is quadratic and buys
nothing where the ground is flat.

Documenting a plugin's config
-----------------------------

A plugin's keys are written in a ``Config::`` block in its **module** docstring. Two readers parse
that block and nothing else: ``roqsim plugins describe`` (and the MCP tool over it), and the page
you are reading -- every plugin listed above renders from it. A block written in a shape they do
not read is a plugin that publicly takes no configuration::

   """Sensor plugin: 2D lidar via batched ray-casting.

   Config::

       lidar:
         rays: 360
         angle_min: 0.0             # trailing text after # is the key's doc, and may
                                    #   wrap onto a bare comment line like this one
         sample:
           resolution: 0.25         # nested keys are published as sample.resolution
   """

The things the readers rely on:

* **The block opens with a line beginning** ``Config`` **and ending** ``::``. Qualify it freely
  ("Config (in addition to ``lidar_common``'s ...)::") and let the qualifier wrap over up to three
  lines -- but the ``::`` must arrive, or there is no block.
* **One key per line, as** ``name: example``. The example is documentation, not a parsed value.
* **Nest as the world YAML nests.** A key opening a mapping is published under the dotted path a
  world writes it at, so the block and the YAML have one shape rather than two.
* **A list is an example, not a block's end.** Under a key holding a list, ``- [4.0, 3.0]`` is an
  example value, and ``- field: geom_friction`` publishes the item's keys under the list's key
  (``overrides.field``). A blank line between groups of keys stays in the block; the block ends at a
  line written left of its keys, which is where the prose after it sits.
* **Put it on the MODULE, not the class.** A class docstring that merely points at the module
  ("See the module docstring.") is ignored in favour of the module's, but a class that documents
  different keys than its module will publish its own.
* **Inherited keys are documented once, on the base.** A device built on shared machinery -- a
  scanner on ``lidar_common``, a depth camera on ``camera_common`` -- documents what distinguishes
  it, and ``roqsim plugins describe`` publishes its block followed by each base plugin's.
* **Every key the plugin reads is in it.** A guard test reads every shipped plugin's source and
  fails on a literal key that neither the block nor the schema publishes, since a caller that checks
  a world against the catalog would refuse that key in a valid world. A key read only to be refused
  with a reason (``seed`` on a sensor that draws from the run's seed) is not a setting and stays out.
  The scan is public, ``roqsim.introspection.undeclared_config_reads(cls)``: it returns the keys a
  plugin class reads and does not publish, so a package that registers plugins of its own can hold
  them to the same rule in its tests.

Prefer the declaration below wherever the keys have types, bounds or units worth checking: prose
cannot be validated, so it drifts, and this block is read by a caller writing a world.

Declaring a plugin's config
---------------------------

Every plugin validates its own config. A plugin may also *declare* that config, so the checks and
the published description come from one place::

   from roqsim.schema import Field

   class PayloadPlugin(Plugin):
       CONFIG_SCHEMA = {
           "mass": Field(float, required=True, minimum=0.0, unit="kg", doc="added to the body's own"),
           "body": Field(str, default="", static=True, doc="body to load (default: the root body)"),
       }

       def configure(self, ctx):
           mass = self.settings.mass                  # the configured value, or the default

       def validate_config(self, config):
           return [...]                               # whatever only this plugin knows

**Declaring it is what enforces it.** The types, ranges, required keys and unknown keys are checked
when the world's plugins are built, beside whatever ``validate_config``
adds; there is no call to remember. A schema the catalog publishes and nothing checks would be
prose with a type annotation.

``roqsim plugins describe payload`` then carries a ``schema`` block: the keys with their **types,
defaults, units and bounds**. That is what a caller generating a world needs and what prose cannot
give it -- and unlike a comment it cannot drift from behaviour, because validation runs on it. The
``parameters`` list every plugin publishes, and this page's ``Config::`` block for the plugin, are
derived from the same declaration, so a plugin with a schema writes **no** ``Config::`` block of its
own: a second copy of its keys in prose is the one that drifts, and a test refuses it.

**It is also how the plugin reads its config.** ``self.settings`` is the config seen through the
schema: ``self.settings.mass`` is the configured value, or the declared default where the world left
the key out, so a default is written once rather than again in ``__init__`` and ``validate_config``.
A name the schema does not declare raises ``AttributeError`` (a ``config.get`` of a misspelt key
returns ``None`` and runs on it), and nothing can be assigned to it. ``validate_config`` reads the
config it is handed with ``self.settings_for(config)``. Nothing is converted beyond an ``int`` read as
a ``float``, so a plugin takes values as they are rather than calling ``float()`` in ``__init__``,
where a wrong type would raise before the check that names it. Keys another owner injects
(``namespace``, ``topics``) stay on ``self.config``, as does a plugin without a schema.

It is opt-in: a plugin without a declaration is unchecked by it, and one with a declaration still
owns ``validate_config``. The schema covers what is the same everywhere; a rule only one plugin has
(two lists the same length, a file that must exist, a cut that must be finite) stays where it
belongs rather than growing the shared vocabulary.

A key that takes more than one shape declares a tuple of types, as ``isinstance`` does:
``Field((float, dict), minimum=0.0)`` is one coefficient or one per actuator, and is published as
``"type": ["float", "dict"]``. The bound applies to the number; a mapping's entries stay with
``validate_config``, which is the rule a schema cannot state for a shape it does not look inside.

A **block of fixed keys** declares them as a schema of its own, on the field that holds it::

   PLANNER = {
       "inflation_radius": Field(float, default=None, unit="m", doc="default: the footprint"),
       "waypoint_radius": Field(float, default=0.3, unit="m", doc="a waypoint counts as reached"),
   }
   CONFIG_SCHEMA = {"planner": Field(dict, schema=PLANNER, doc="the path between points")}

Its keys are checked like the top level's and named by their path (``'planner.waypoint_radius' must
be float``), and an unknown one is refused with a suggestion, whatever ``STRICT_KEYS`` says: nothing
is injected into a block, so its schema is complete. ``self.settings.planner.waypoint_radius`` reads
0.3 whether the world wrote the block or not -- a block's default is its keys' defaults, so it
declares none of its own. ``describe`` publishes the keys under the block's ``fields``, and the
``Config::`` block on this page nests them as a world writes them. A block whose keys are open (a
model's parameters, passed through) stays a plain ``Field(dict)``.

A **mapping from names the world chooses** -- one entry per actuator of a model -- declares what each
value is, as a field of its own::

   CONFIG_SCHEMA = {"each": Field(dict, values=Field(dict, schema=GAINS), doc="by actuator name")}

Every value is checked against it and named by its path (``'each.wrist_3.p' must be >= 0.0``), a
value declared as a block strictly. ``self.settings.each`` is a read-only mapping of the names the
world wrote, each read through the field -- ``self.settings.each["wrist_3"].p``, with the block's
defaults filled. ``describe`` publishes the value's field under ``values``, and the ``Config::``
block shows it as one ``<name>:`` entry. ``roqsim.actuators.ACTUATORS`` is declared this way.

A word **from another vocabulary** -- MuJoCo's ``kp`` where a gain block says ``p``, its actuator
type ``motor`` where a choice says ``effort`` -- is declared as a ``hint`` on the field that refuses
it: ``Field(dict, schema=GAINS, hints={"kp": "use 'p'"})`` for a key of a block,
``Field(str, choices=..., hints={"motor": "use effort"})`` for a value. It is refused like any other
unknown key or value, in one error that carries the hint in place of the nearest-name suggestion,
and nothing reads it. A word at the top level -- a key the plugin no longer reads, under its new
name -- goes into the class's ``CONFIG_HINTS``: ``{"press_force": "press: {max_force: <N>}"}``.

A plugin with a schema reads only the keys it declares, plus the ones another owner puts there
(``roqsim.schema.INJECTED_KEYS``: a manifest's ``prefix``, the transport keys, a sensor's ``fault``
block, and ``present``, which the base class checks for every plugin). The same guard test holds
every shipped schema to it.

**An unknown key is refused.** That is the check nothing else can do -- an unknown key is a typo,
and ``above_Z`` silently leaving the ceiling standing looks exactly like the plugin not working. The
keys a component carries without the world's author writing them are known centrally, so a schema
lists only its own. A plugin whose schema cannot be complete -- one that passes keys on to something
it does not own -- opts out and says why::

   STRICT_KEYS = False
   OPEN_KEYS = "the rest is handed to the policy, which checks it"

``describe`` publishes the reason beside ``strict_keys: false``, and the guard test refuses an open
schema without one.

Declaring a plugin's endpoints
------------------------------

A plugin marks the methods that are its I/O ports (see :doc:`interfaces` for what an endpoint is).
The method is the endpoint: its name is the endpoint's name, its docstring's first line the
endpoint's documentation, its signature the endpoint's schema, and its payload one of the neutral
types of ``roqsim.types`` or a dataclass of the plugin's own. A complete plugin:

.. code-block:: python

   import numpy as np

   from roqsim import endpoint
   from roqsim.plugin import Plugin
   from roqsim.types import AngularSpeed, JointState, Odometry, Speed, Twist

   class Base(Plugin):
       requires_owner = True

       def __init__(self, config=None, **kw):
           super().__init__(config, **kw)
           self.odom_rate_hz = float(self.config.get("odom_rate_hz", 50.0))
           self.publish_joint_states = bool(self.config.get("publish_joint_states", True))
           self.pose = [0.0, 0.0, 0.0]
           self.twist = (0.0, 0.0)

       @endpoint.stream(Twist)
       def cmd_vel(self, vx: Speed, vy: Speed = 0.0, wz: AngularSpeed = 0.0) -> None:
           """Body-frame velocity command, applied once per step.

           Args:
               vx: forward speed
               vy: sideways speed; this base drops it
               wz: yaw rate
           """
           self.twist = (vx, wz)

       @endpoint.out(rate="odom_rate_hz", ros2={"emit_tf": True})
       def odom(self) -> Odometry:
           """Odometry of the base."""
           x, y, yaw = self.pose
           return Odometry.planar(x, y, yaw, vx=self.twist[0], wz=self.twist[1])

       @endpoint.out(rate="odom_rate_hz", when="publish_joint_states")
       def joint_states(self) -> JointState:
           """The wheels' positions and velocities."""
           return JointState(["left", "right"], np.zeros(2), np.zeros(2))

       @endpoint.command
       def stop(self) -> None:
           """Stop the base now."""
           self.twist = (0.0, 0.0)

Over ROS this is ``geometry_msgs/Twist`` on ``cmd_vel``, ``nav_msgs/Odometry`` on ``odom`` with its
``odom -> base_link`` transform, ``sensor_msgs/JointState`` on ``joint_states`` and a
``std_srvs/Trigger`` service ``stop``, each under the namespace of the entity the plugin is nested
in. The plugin names no ROS type: the bridge maps each payload type to its message.

**Kinds.**

* ``endpoint.out`` -- the method takes no parameters and returns the payload, on the physics thread
  when a bridge reads it. The return annotation is the payload's type.
* ``endpoint.command`` -- a request with an outcome. ``write`` can be called from any thread and
  returns a future holding what the method returned or raised; the method runs on the physics
  thread. A command without parameters is a ``Trigger`` service over ROS.
* ``endpoint.stream`` -- an inbound stream. ``write`` keeps the latest parameters, and the method is
  called with the newest once per step; values superseded within a step are never applied.

**Payloads.** A ``stream`` or ``command`` names its payload type as the decorator's argument
(``@endpoint.stream(Twist)``), and its parameters are the fields of that type it uses, by name and
unit -- a parameter that is not a field, or is in another unit, is refused when the class is read.
Or it takes one parameter annotated with the type, which receives the whole value. An ``out``
returns the type. Payloads are dataclasses, never positional tuples.

**Parameters and fields.** Annotate with the unit aliases of ``roqsim.types`` (``Speed``,
``AngularSpeed``, ``Angle``, ``Degrees``, ``Length``, ``Force``, ``Torque``, ``Mass``, ``Duration``,
``Frequency``, ``Acceleration``; ``Point3``, ``Quaternion``, ``Velocity3``, ``AngularVelocity3``,
``Force3``, ``Torque3``, ``Acceleration3`` for vectors), or ``Annotated[float, Unit("...")]`` with
a unit spelled as a config ``Field``'s. Document a parameter in the docstring's ``Args:`` section and
a dataclass field in its ``Attributes:`` section; a doc string inside ``Annotated`` is refused, as is
an ``Args:`` entry naming no parameter. A parameter without a default is required. A bridge passes
parameters by name, as a mapping. A bare value (not a mapping) is shorthand for an endpoint with
exactly one parameter: it binds to that one. An endpoint with no parameters refuses it, and one with
several refuses it naming them, never guessing::

   override.write(True)            # def override(self, data: bool) -> data=True
   override.write({"data": True})  # the same, spelled out

A mapping always names parameters, so a single ``dict`` parameter is still passed wrapped.
``write`` refuses a missing, unknown or mistyped parameter before anything is queued, naming each
(:class:`~roqsim.endpoint.ParameterError`). ``roqsim plugins describe <name>`` publishes all of
it, and how each installed transport carries the endpoint, without building a world. Annotations
must resolve at run time: import a type used in one at module level, not under ``TYPE_CHECKING``.

**Options** name attributes or config keys rather than wrapping them in lambdas:

* ``rate="odom_rate_hz"`` -- an ``out``'s publish rate, from the plugin attribute of that name, else
  the config key; a number is a fixed rate.
* ``when="publish_joint_states"`` -- the endpoint exists only when that attribute (else config key)
  is true.
* ``name=`` -- where the endpoint's name is not the method's.
* ``each="joint_names"`` -- a family, one endpoint per item, named ``<name>/<item>`` (or ``name``
  with ``{item}`` substituted); the method gets the item as its first argument.
* ``owner=`` / ``namespace=`` -- an endpoint that belongs to another entity than the one the plugin
  is nested under (``endpoint_owner``, ``endpoint_namespace``).
* ``lazy=True`` -- an ``out`` whose read is skipped while nobody subscribes; ``lazy="lazy"`` reads
  it per instance from that attribute (else config key), and describe names the key.
* ``record="stored" | "rebuilt" | False`` -- how a recording keeps an ``out`` where the rule would
  not (:ref:`recording-what-crossed`); ``False`` takes ``record_reason=`` saying why it is not
  recorded, and the recording lists it with that reason. A ray-cast sensor states its payload's size
  with ``output_bytes(endpoint)``, which the rule weighs against its rate.
* ``confirm="report"`` -- a ``command`` whose effect is only known after a step (a fault that landed
  or did not) names an ``out`` endpoint of the same plugin whose value, recorded in the
  ``post_step`` of the step that applied the command, confirms it: a caller over the control socket
  (:doc:`control`) gets that value in the reply.

Each also takes a callable of the plugin (``(plugin, item)`` in a family) for a value that has to be
computed.

**Transport hints are deviations.** ``ros2=`` gives only what the type's mapping does not: a frame
id (``frame_id``, ``child_frame_id``), ``stamped`` (``TwistStamped`` for a ``Twist``, ``Pose``
rather than ``PoseStamped``), ``emit_tf``, a ``static_tf``, ``static``, ``tf`` (a robot's own
moving frames, on the bridge's TF topic with both ends namespaced), a ``topic`` other than the
endpoint's name, a ``qos``, a ``field`` of a structure to publish alone, or ``type`` naming a message the type
maps to by field name (see below). A dict, a callable of the plugin returning one -- for a value
``configure`` resolves -- or ``None`` to keep the endpoint off ROS. The control socket
(:doc:`control`) serves every endpoint as its payload type, with no hint; ``ipc=None`` keeps one off
it.

**A topic derived from another endpoint's.** A hint's ``topic`` (a service's ``name``) may name
another endpoint of the same plugin in braces: it is rendered when the plugin registers, from the
topic that endpoint is carried on after the world's ``topics:``, so renaming the one moves the other
with it. ``..`` steps out of that topic's last segment, as in a path. A name the plugin does not
register fails the world::

   @endpoint.out(ros2={"type": "sensor_msgs.msg.CompressedImage", "topic": "{image}/compressed"})
   def image_compressed(self) -> Image: ...        # topics: {image: /cam/rgb} -> /cam/rgb/compressed

   @endpoint.out(ros2={"topic": "{depth}/../camera_info"})
   def depth_camera_info(self) -> CameraInfo: ...  # beside the depth image

**Transforms.** An endpoint returning a ``Transform`` (``parent``, ``child``, ``translation`` in m,
``rotation`` as ``(w, x, y, z)``) or a ``Transforms`` (a list of them) publishes a
``tf2_msgs/TFMessage`` stamped with sim time: the parent is the value's, or the ``frame_id`` hint
(default ``map``) where the value leaves it empty, namespaced as every frame id is; the child is
published as given. On ``/tf`` it takes ``topic: /tf``. With ``static: true`` the endpoint's first
value is sent once on the latched ``/tf_static`` instead, parent and child namespaced, as a
``static_tf`` hint's transforms are::

   @endpoint.out(ros2={"static": True, "frame_id": "base_link"})
   def mounts(self) -> Transforms:
       """The fixed links of the sensor mount."""

**Registration is the engine's.** After a plugin's ``configure`` returns, the engine registers its
endpoints (``Plugin.register_endpoints``), so an option may read what ``configure`` resolved, and a
bridge listed later binds them. A test that calls ``configure`` itself calls
``plugin.register_endpoints(ctx)`` after it. A port whose name or number is only known during the run
is added with ``ctx.interface.add(Endpoint(...))``. The method never posts to the physics thread
itself: marshalling is the framework's.

**The world renames and tunes.** A plugin's ``topics:`` renames an endpoint (absolute with a leading
``/``, else under its namespace), its ``qos:`` sets its quality of service, and its ``frame_ids:``
the ROS frames it is stamped in -- ``frame_id``, and for an odometry ``child_frame_id`` too, both
under the namespace. All three are keyed by endpoint name and applied by the framework and the
bridge, so no plugin reads them::

   diff_drive:
     topics: {cmd_vel: /teleop/cmd_vel}
     qos: {odom: sensor_data, cmd_vel: {reliability: best_effort, depth: 1}}
     frame_ids: {odom: {frame_id: vision, child_frame_id: body}}

``frame_ids:`` wins over a plugin's own key for the same frame, such as a wheeled drive's
``odom_child_frame``. An odometry's ``child_frame_id`` -- set either way -- may name a frame inside
the robot's own static chain, as a driver whose odometry places ``body`` rather than ``base_link``
does. The chain is then rooted there: each static transform from that frame up to the robot's root
is published the other way round (``body -> base_link``), the same rigid link, and the odometry
states that frame's pose and twist rather than the root's, so no frame has two parents and every
frame stands where it did; the log says which chain was turned. An odometry that implies no
transform only has its pose and twist stated for the frame it names. This happens in the
simulator, so an in-process reader, a recording and the ROS bridge all see the same tree. A child
that no transform of the robot places -- a frame another publisher owns -- changes nothing, and a
``frame_id`` is not checked against any tree. A ``frame_ids:`` naming an endpoint the plugin does not
register, a ``child_frame_id`` for one that places no child, and one for an endpoint kept off ROS
fail the world, and so do a child that a sensor's mount transform places, a turn that would give
such a mount's frame a second parent, and a child away from the root of an odometry whose value is
not an ``Odometry``.

Custom types and QoS
~~~~~~~~~~~~~~~~~~~~

**Any dataclass is a payload.** Fields annotated with unit aliases, nested dataclasses, and numpy
arrays with a ``Shape`` (``Annotated[NDArray[np.float64], Shape(None, 3), Unit("m")]``) are
described, documented and checked like a core type's -- a ``command`` taking one checks a mapping
of its fields, nested ones included. On ROS it travels one of three ways:

1. **By field name**, onto the message its hint names::

      @dataclass
      class Push:
          linear: Vec    # a dataclass with x, y, z
          angular: Vec

      @endpoint.out(ros2={"type": "geometry_msgs.msg.Accel"})
      def push(self) -> Push: ...

   Each field must be a field of the message of a fitting kind -- a float to a float or integer, a
   sequence to a sequence or array, a nested dataclass to a nested message. A message's ``header``
   the payload does not carry is stamped by the bridge. When the bridge binds the endpoint it
   refuses a field that does not fit, naming it and the message's fields; nothing is dropped
   silently. An ``in`` endpoint with plain parameters maps its parameters the same way.
2. **By a converter its package registers once**: an entry in the ``roqsim.ros2_types`` entry-point
   group loading a ``roqsim_ros_messages.typemap.RosType`` (or several) -- the type, the messages it
   travels as, and a ``fill``/``decode`` pair for each. Every endpoint of that type is then on ROS
   with no hint. ``roqsim_sensors.ros2_types`` is one: a GNSS fix, 3D object
   detections and 2D boxes as ``NavSatFix``, ``Detection3DArray`` and ``Detection2DArray``.
3. **Not at all**: with neither, the endpoint is not on ROS. ``roqsim plugins describe`` says so and
   why, and the bridge logs it; an endpoint that gave ROS hints and still has no mapping fails the
   bridge instead.

**QoS.** Every topic defaults to ``default`` (reliable, volatile, keep last 10); TF keeps its own. A ``qos`` hint or a world's ``qos:`` entry is a preset -- ``default``,
``sensor_data`` (best effort, depth 5), ``services_default``, ``latched`` (transient local, depth 1)
-- or a mapping of ``reliability`` (``reliable``/``best_effort``), ``durability``
(``volatile``/``transient_local``), ``history`` (``keep_last``/``keep_all``) and ``depth`` over
``default``. The world's wins over the hint. A ``qos:`` naming an endpoint the plugin does not
register fails the world, naming the ones it has. ``roqsim plugins describe`` shows each endpoint's
QoS, and ``roqsim describe`` on a running simulation the effective one the ROS bridge used.

Converting a plugin
~~~~~~~~~~~~~~~~~~~

A plugin that still builds ``Endpoint(...)`` in ``configure`` is converted one endpoint at a time,
and its ROS interface -- topic, type, service, action, frames, rate, QoS -- stays exactly as it was:

1. **The method.** The ``read`` or ``write`` becomes the decorated method, named as the endpoint.
   A method the plugin also calls in process under its old name (a ``RobotHandle``'s ``read_odom``)
   stays beside it, plain.
2. **The payload.** A positional tuple becomes a type of ``roqsim.types`` (``Odometry.planar(...)``
   for a planar odometry, ``Wrench(force, torque)``, ``JointState(names, positions, velocities)``)
   or a dataclass of the plugin's. An ``in`` endpoint's parameters become that type's fields by name
   (``vx``, ``vy``, ``wz`` of a ``Twist``).
3. **The hints.** Delete ``type`` (the payload's mapping gives it), ``topic`` where it is the
   endpoint's name, ``self.topic_override(...)`` (the framework applies ``topics:``; a topic built
   from another endpoint's becomes a ``{name}`` template), and any value the mapping defaults to
   (``frame_id: odom`` on odometry). What stays is a real deviation. A ``rate_hz=lambda self:
   self.x`` becomes ``rate="x"``, a surrounding ``if`` becomes ``when="x"``, and a per-instance
   ``lazy`` becomes ``lazy="x"``.
4. **Owner and namespace.** Delete them where they are the entity the plugin is nested under;
   otherwise override ``endpoint_owner`` or pass ``owner=`` / ``namespace=``.
5. **The kind.** A setpoint topic is a ``stream``, a service a ``command``, and an input that must
   see every value in order (a trajectory, a queue of goals) a ``command`` too, since a stream keeps
   only the latest. Any ``ctx.post`` in the write goes: the framework queues it. A loop becomes a
   family (``each=``).
6. **Prove it.** Record every endpoint (owner, namespace, name, direction, rate, lazy) and what the
   bridge resolves for it (``roqsim_ros_messages.typemap.resolve``: type, topic, QoS, frames) across the
   worlds that use the plugin, before and after, together with the messages its outputs fill; both
   must be equal. A test that called ``write(payload)`` passes the mapping of parameters.

An endpoint that only carries a model's fixed frames returns them with ``static: true``
(``roqsim.frames.static_transforms_of`` turns the frame dicts into ``Transforms``); a plugin that
still builds its endpoints by hand adds ``roqsim.frames.static_tf_endpoint``, which does the same.
Where a ``static_tf`` hint on an endpoint with nothing else to publish becomes such an endpoint, its
transforms are unchanged: they are sent once on the latched ``/tf_static`` on the first step, and the
idle ``tf`` publisher the hint's endpoint held goes.

What stays hand-built: a port whose name or number is only known *during* the run, and a plugin's
own transport thread (``px4_sitl``'s socket reader posts what it received; that is not an endpoint).

**The follow-ups.** One pull request per package, each leaving every ROS interface unchanged:

.. list-table::
   :header-rows: 1
   :widths: 22 50 28

   * - Package
     - Plugins (endpoints)
     - Needs
   * - ``roqsim_manipulation``
     - ``arm_controller`` (``joint_states``, ``controller_state``; ``follow_joint_trajectory``
       action and ``joint_command`` as FIFO commands; ``joint_velocity``, ``gripper_cmd``),
       ``cartesian_admittance`` (``target_frame``, ``target_wrench``; ``current_pose``,
       ``tracking_error``)
     - --
   * - ``roqsim_humanoid``, ``roqsim_quadruped``, ``roqsim_aerial``, ``roqsim_walker``,
       ``roqsim_nav``, ``roqsim_assets``
     - ``g1_locomotion``, ``oli_locomotion``, ``spot_locomotion`` (``cmd_vel``, ``stand``, ``sit``,
       ``motor_power``; ``odom``, ``joint_states``, ``posture``), ``agibot_g2_controller`` (``joint_states``; ``joint_command``),
       ``quadrotor_controller`` (``cmd_pos``; ``odom``), ``multirotor_motors`` (``motor_cmd``),
       ``walker`` (``play``, ``stop_clip``, ``look_at``;
       ``body_poses``, ``clips``), ``navigator`` (its route commands), ``conveyor`` (``speed``,
       ``start``, ``cancel``; ``package_pose``, ``status``), ``door`` (``openness``, ``openness_goal``, ``start``,
       ``cancel``; ``openness_state``, ``status``), ``prop_trajectory``
       (``stage_progress``)
     - families: ``navigator`` (one command per configured route endpoint); owner: ``conveyor``,
       ``door``, ``prop_trajectory``, ``walker`` (the entity each registers), and ``conveyor``'s
       ``package_pose`` (``owner=`` the package entity, ``namespace=""``)
   * - ``roqsim_ros_bridge`` (bridge side)
     - the action handlers (``actions.py``) hand a typed endpoint its named parameters, as
       ``services.py`` and the subscriptions already do through ``params.payload_for``
     - --

A last pull request removes the old way: no installed plugin calls ``ctx.interface.add(Endpoint(...))``
or posts from an endpoint's write, a test enforces it over every entry point in ``roqsim.plugins``,
and ``payload_for``'s positional form for an untyped endpoint goes.

Degrading a sensor mid-run
--------------------------

``model_override`` changes the *physics*. Its counterpart changes what a sensor **reports** — a lidar
that starts dropping returns halfway down a corridor, a scanner whose noise triples when it fogs up.
That perturbation belongs in the sensor's own config (§9.1), not in a model field, so it is written
there and needs no plugin of its own::

   components:
     - spawn_robot: {model: turtlebot4}
       name: robot
       components:
         - spawn_sensor: {}          # the manifest's RPLIDAR mount, by its label
           name: rplidar
           components:
             - lidar:
                 range_stddev: 0.01
                 dropout_percent: 2.0
                 fault: {dropout_percent: 60.0, range_stddev: 0.35}   # held while active

The sensor is nominal until the fault is switched on, so adding a ``fault:`` block changes nothing
about a run that never fires it. A scenario switches it through the ``override`` command of the
sensor's **address**::

   entity_call(entity: 'robot.rplidar.lidar', command: 'override', value: 'true')
   wait elapsed(8s)
   entity_call(entity: 'robot.rplidar.lidar', command: 'override', value: 'false')

which the control socket serves as ``robot/rplidar/lidar/override`` (confirmed by its
``override_verified`` report), and over ROS 2 the same switch is a ``std_srvs/SetBool`` at ``robot/rplidar/lidar/override``, with
``robot/rplidar/lidar/override_state`` and ``.../override_verified`` reporting back. The address is the dotted
path of labels with dots as slashes, because a dot is not legal in a ROS name; a bare ``lidar`` would
name neither of a robot's two lidars.

It mirrors ``model_override`` in the three ways that matter, rather than re-deciding them:

* **Severity is configured, not sent.** The ``fault:`` values are ordinary config, so sweeping how bad
  the fault gets is ``components.robot.rplidar.lidar.fault.dropout_percent`` — an experiment factor,
  deterministic per cell and in the run's provenance. One bit crosses the wire.
* **The world never decides when.** No time trigger, no condition trigger; a fault's timing is the
  experiment's independent variable.
* **A fault that changed nothing is reported as such.** Applying a block whose values already equal
  the nominal reports ``no_effect``, and ``entity_call``'s ``require_verified`` fails the trial
  on it — an unfaulted outcome wearing a faulted label is worse than a failed run. A *restore* has
  nothing to verify and reports ``untested``.

**Only keys the sensor reads per frame may be written.** Each sensor declares its own allowlist; on
the ray-casting sensors that is ``range_stddev``, ``range_stddev_relative``,
``range_stddev_relative_from``, ``range_resolution``, ``dropout_percent``, ``max_range``, ``range_min``
and ``rate_hz``, plus ``detection_min`` and ``detection_max`` on the 2D ``lidar``, and on the ``imu`` it is the noise, the biases and ``orientation`` -- so a trial can
drop the attitude channel or triple the rate noise partway through, which is what an IMU failure
looks like to a localisation filter. Everything else is refused **at load**, by name, with the reason — ``rays``,
``angle_min`` and ``angle_max`` because they change a ``LaserScan``'s length or the bearing its
indices mean, and ``site``/``frame_id``/``exclude_body`` because they are consumed once at
``configure``. This is the ``geom_size`` rule from the physics channel: a value that writes fine,
takes effect nowhere, and reads back as though it had is worse than one that is refused.

A fault does not survive ``reset``: one process serves several trials, and a fault leaking into the
next would quietly turn a nominal control cell into a degraded one.

Bases: four geometries, one interface
-------------------------------------

``diff_drive``, ``omni_drive``, ``ackermann_drive`` and ``tricycle_drive`` publish the same
endpoints -- ``cmd_vel`` in, ``odom`` and ``joint_states`` out -- so a stack does not know which it
is driving until it asks for something the geometry cannot do. That is the point of the last two: a
car, and a tricycle whose steered wheel stops short of 90 degrees, **cannot turn in place**, and
``cmd_vel`` with ``v = 0`` and a yaw rate moves either nowhere at all. A planner that emits that
command is a planner that would not move the real vehicle, and approximating a car with a
differential base and a small angular limit hides exactly the failure the experiment is looking for.

**What a real base offers its stack.** Three keys on ``diff_drive`` are the base driver's
behaviour rather than the kinematics', and a model that states its robot's interface states them in
its manifest -- the TurtleBot 4's does. ``cmd_vel_timeout`` is on every plugin that takes a
``cmd_vel`` (see `A velocity command: odometry and the watchdog`_); the other two are
``diff_drive``'s alone::

   - diff_drive:
       cmd_vel_timeout: 0.5          # the watchdog every base driver has; 0 (default) holds a command
       odom_rate_hz: 62.0            # the rate odom (with its TF) and joint_states are published at
       publish_joint_states: false   # when a joint_state_publisher covers the whole robot

``cmd_vel_timeout`` is off by the plugin's default because an in-process driver sets a twist once
and steps; a stack republishes at a rate and expects a dead publisher to leave a stationary robot,
and the stop goes through the same acceleration ramp as any command. ``publish_joint_states``
exists for the consumer that needs a passive joint -- a suspension travel, a caster swivel -- in
the **same** message as the wheels: the core ``joint_state_publisher`` publishes every hinge and
slide joint of the entity in one message, the way ``ros2_control``'s ``joint_state_broadcaster``
does, and the base's own two-joint message is then switched off rather than left to interleave
with it. Either message carries the joints as the step started (``ctx.step_start``), the instant
of the step's odometry, poses and scan::

   - spawn_robot: {model: turtlebot4}
     name: robot
     components:
       - diff_drive: {publish_joint_states: false}
       - joint_state_publisher: {rate_hz: 62}      # every joint, names without the spawn prefix

A robot's moving links reach TF through the core ``link_tf``: every body of the entity with a joint
of its own, each as a transform from its parent, live, on the bridge's TF topic with both frames
under the robot's namespace -- what a driver or ``robot_state_publisher`` would publish, without a
URDF. ``links`` renames a body to the frame a stack expects; Spot's manifest uses it for
``spot_ros2``'s leg names. A world that runs its own ``robot_state_publisher`` switches it off
(``enabled: false``), since two publishers of one link conflict::

   - spawn_robot: {model: my_robot}
     name: robot
     components:
       - link_tf: {rate_hz: 50, links: {base_link: body, fl_hip: front_left_hip}}

The command's message type is the stack's choice, not the base's, so it stays a world key:
``stamped_cmd_vel: true`` where the stack publishes a ``TwistStamped`` -- a TurtleBot 4's own nav2
configuration does, and with the Create 3 nodes the base listens where ``motion_control``
republishes (``topics: {cmd_vel: diffdrive_controller/cmd_vel}``). Getting it wrong is not silent:
the ROS bridge asks the graph once a second and fails the run when a peer of another type sits on
one of its topics, naming the topic, both types and both sides.

``ackermann_drive`` needs the model's four names -- two steered joints and two driven ones, left then
right -- plus the wheelbase and the widths its geometry comes from::

   components:
     - spawn_robot: {model: my_car}
       name: robot
       components:
         - ackermann_drive:
             wheelbase: 0.32
             track: 0.24
             steer_track: 0.20
             max_steer_angle: 0.5
             steer_actuators: [left_steer_motor, right_steer_motor]
             steer_joints:    [left_steer_joint, right_steer_joint]
             drive_actuators: [rear_left_motor, rear_right_motor]
             drive_joints:    [rear_left_joint, rear_right_joint]

The two front wheels are steered by *different* angles and the two rear wheels driven at *different*
speeds, both derived from the same curve -- the inner wheel of a turn follows a tighter radius, and a
shared value would scrub the tyres. Both splits vanish as the curve straightens.

**Which width is which.** A real car has three and they are not interchangeable: the separation of
the two *steering axes*, the separation of the front wheel centres, and the driven axle's track. The
two splits are measured across different ones, so there are two keys. ``steer_track`` is the width
the steer split pivots about -- the steering axes, which on most vehicles are inboard of the wheels
since a kingpin sits inside the hub -- and ``track`` is the driven axle the drive split is measured
across. ``steer_track`` defaults to ``track``, which is exact for a design whose steering axes sit at
its wheel centres; anywhere else, leaving it out overstates the steer split at every radius, and the
front wheel centres (neither of the two) overstate it whichever key they are passed as.

It also accepts the message a car-like stack already speaks. ``ackermann_cmd`` takes an
``ackermann_msgs/AckermannDriveStamped`` on ``drive``, beside the ``cmd_vel`` every base here
publishes::

   ros2 topic pub /drive ackermann_msgs/msg/AckermannDriveStamped \
     '{drive: {steering_angle: 0.3, speed: 0.6}}'

The message's ``steering_angle`` is defined as *the yaw of a virtual wheel located at the center of
the front axle*, which is exactly the centre angle this plugin splits into two, so nothing is
converted on the way in. **That is what makes it more than an alias for a twist**: a twist states a
curvature, ``w / v``, which says nothing at rest -- so through ``cmd_vel`` a stopped car's rack can
only hold the angle it has. Through ``ackermann_cmd`` a stopped car can turn its wheels, which is
what a real one does while parking, and what a car-like stack sends when lining up before it moves
off. Whichever of the two commands arrived last owns the angle; they are never merged, because a
stated angle and a curvature are two ways of saying the same thing and averaging them obeys neither.

Both interfaces are kept because their consumers differ. Nav2 plans for car-like vehicles perfectly
well -- Smac Hybrid-A* and the state-lattice planner both take a minimum turning radius -- but its
controller commands a twist (``Twist``, or ``TwistStamped`` with ``enable_stamped_cmd_vel``), so a
car driven by Nav2 needs ``cmd_vel`` (`Choosing a drive for a new robot`_ has the configuration). A
stack built around ``ackermann_msgs`` needs the other. Neither is a superset of the other.

Its odometry is dead reckoning like the others', and it drifts on a curve where the tyres slip. That
is left visible rather than corrected by a scrub factor: a skid-steer's scrub is systematic enough
for ``diff_drive``'s ``slip_factor``, while a tyre's slip angle varies with speed and load, so a
constant would only make the estimate look better than the sensor it stands for.

.. _tricycle-drive:

``tricycle_drive`` is the other car-like base: **one** steered wheel on the centre line and a fixed
axle, which is how three-wheel counterbalance forklifts, tuggers, pallet trucks and many AGVs are
built. ``base_link`` must be the centre of the fixed axle, since that is the point such a vehicle
always turns about, and ``steer_offset`` is the signed distance to the steering axis -- negative for
a rear-steered forklift, positive for a front-steered tugger::

   - tricycle_drive:
       drive: axle                   # the fixed axle's two wheels are driven; or steer_wheel
       steer_offset: -1.393          # rear wheel, 1.393 m behind the axle
       wheel_radius: 0.229
       track: 0.930
       max_steer_angle: 1.396        # must be < pi/2
       steer_actuator: steer_motor
       steer_joint: steer_joint
       drive_actuators: [drive_wheel_left_motor, drive_wheel_right_motor]
       drive_joints: [drive_wheel_left_joint, drive_wheel_right_joint]
       passive_joints: [steer_wheel_joint]   # published in joint_states, never commanded

A twist ``(v, w)`` moves the steered wheel's point at ``(v, w * steer_offset)``, so the wheel is
pointed along it, ``atan(w * steer_offset / v)``, and clamped to its lock -- a rear wheel therefore
steers *right* for a left turn going forward. With ``drive: axle`` the two fixed wheels are split
like a differential across ``track``, using the **measured** steering angle so that neither scrubs
while the wheel is still slewing; near full lock the inner wheel runs backwards, as on the real
truck, and ``max_wheel_speed`` caps the outer one. With ``drive: steer_wheel`` the steered wheel is
driven at ``v / cos(delta)``. ``steer_offset`` and ``track`` are checked against the model's own
joint positions at ``configure`` and a disagreement over a centimetre is refused.

A zero-speed twist moves nothing and leaves the steered wheel where it is, for the reason given for
``ackermann_drive``: a lock short of 90 degrees cannot pivot the vehicle about its axle centre, and
at full lock it still turns about a point ``|steer_offset| / tan(max_steer_angle)`` to the side. The
plugin therefore declares ``kinematics="ackermann"`` on its ``RobotHandle``. Its odometry takes the
speed from the driven wheels and the yaw rate from the measured steering angle; ``passive_joints``
exist because ``robot_state_publisher`` leaves a link out of TF until every movable joint above it
has a state. Like ``diff_drive`` it takes ``odom_rate_hz`` and ``publish_joint_states``.

Both car-like drives ramp the commanded speed at two rates: ``accel_limit`` while gaining speed and
``decel_limit`` while losing it -- towards a slower target, to a stop, or on a reversal down to rest,
after which the new direction is gained at ``accel_limit``. ``decel_limit`` defaults to
``accel_limit``; either at 0 is instant.

Choosing a drive for a new robot
--------------------------------

Pick the plugin by how the robot's wheels are steered, start from the ``roqsim_mobile`` model or
section named beside it (a bundled model has a demo world and a ``tests/test_<model>_scene.py``), and
give Nav2 the configuration in the last column (``ros2_ws/src/roqsim_nav2_example``):

.. list-table::
   :header-rows: 1
   :widths: 22 22 20 36

   * - wheels
     - plugin
     - start from
     - Nav2 configuration
   * - two driven wheels and casters (differential)
     - ``diff_drive``
     - ``turtlebot3_waffle``
     - ``params/nav2_params.yaml``: it turns in place
   * - four or more driven wheels, none steered (skid-steer)
     - ``diff_drive`` with ``slip_factor``
     - ``husky_a200``
     - ``params/nav2_params.yaml``
   * - mecanum or omni wheels
     - ``omni_drive``
     - ``ridgeback``
     - ``params/nav2_params.yaml`` drives it; the example ships no holonomic controller, so the
       sideways axis goes unused until one is configured (MPPI's ``Omni`` motion model)
   * - independently steered wheels (swerve)
     - ``omni_drive`` with ``steer_joints``
     - ``mpo_700``
     - as for mecanum
   * - two steered front wheels, a fixed rear axle (a car)
     - ``ackermann_drive``
     - ``piracer``
     - ``params/nav2_params_carlike.yaml`` + ``params/carlike_piracer.yaml``
   * - one steered wheel, a fixed axle (a tugger, pallet truck, three-wheel forklift)
     - ``tricycle_drive``
     - :ref:`its section above <tricycle-drive>`; no model is bundled
     - ``params/nav2_params_carlike.yaml`` + a ``params/carlike_<robot>.yaml`` like the PiRacer's

The last two cannot turn in place, and ``nav2_params.yaml``'s rotate-to-heading controller leaves
them standing still. ``nav2_params_carlike.yaml`` is the stack that drives them -- Smac Hybrid-A*
over Reeds-Shepp motions and Regulated Pure Pursuit that reverses and never rotates on the spot --
and a small per-robot file beside it holds what depends on the robot: the footprint about
``base_link`` and the ``minimum_turning_radius``. The physical minimum comes from the geometry,
``wheelbase / tan(max_steer_angle)`` or ``|steer_offset| / tan(max_steer_angle)``; the planning value
is chosen above it, so the controller keeps some lock in hand. ``nav2_carlike.launch.py
robot:=<model>`` brings one up, and ``test/test_nav2_carlike_goals.py`` drives the PiRacer to a goal
that needs a turn and one that needs reversing (:doc:`nav2_example`).

A velocity command: odometry and the watchdog
---------------------------------------------

Every plugin that takes a body-frame twist keeps the same two promises to the stack driving it --
``diff_drive``, ``omni_drive``, ``ackermann_drive``, ``tricycle_drive``, ``spot_locomotion``,
``g1_locomotion``, ``oli_locomotion``, and ``quadrotor_controller`` for its velocity command. Both are in
:mod:`roqsim.odometry`, for a plugin of your own to keep too.

**Odometry starts at zero where the robot was spawned.** The ``odom`` frame is the spawn pose: the
first ``odom`` message reads ``(0, 0, 0)`` whatever the world's ``pose:``, and driving forward reads
as ``+x`` whatever the spawn heading. A wheeled base integrates its wheels from zero, so its
odometry drifts as wheel odometry does. A legged controller reads its base pose from the simulator
and states it relative to the spawn pose, so its odometry is exact, and its ``z`` stays the base
height, so ``base_link`` stands where the robot does. Its ``odom`` is level by default, heading only,
as a 2D stack expects; ``odom_orientation: full`` on a legged controller (``spot_locomotion``,
``g1_locomotion``, ``oli_locomotion``) states the body's roll and pitch as well, and the twist in
the body frame, for a 3D mapping stack whose sensors see the body tilt
(:class:`roqsim.odometry.OdomOrientation`). The true pose is not in ``odom``: it is the
core pose endpoint ``sim/entities/<name>/pose`` and the run's recording (:doc:`ground_truth`). A ``map -> odom`` identity is therefore right
only for a robot spawned at the map origin facing ``+x``.

**Odometry describes the instant of its stamp's other outputs** (architecture §2, "One instant per
step"): the step's start, or its end under ``rk4``. A wheeled base reads its wheels and steering at
that instant (``ctx.step_start``) and adds each step's velocity of it times ``dt``. Every
integrator but ``rk4`` updates positions semi-implicitly, reaching the start pose the same way, so
``odom``, ``joint_states``, the scan and the ground truth of one stamp describe one instant, one
physics step before the stamp; under ``rk4`` the sum reaches the poses' instant to first order in
``dt``. A legged base's pose is the body pose ``mj_step`` left and its twist that instant's
(:func:`roqsim.odometry.planar_odom` takes both), and the quadrotor senses its ``odom`` after the
step for the same reason.

**A command expires.** ``cmd_vel_timeout`` (seconds of sim time) is how long a command holds; once
the last one is older, the robot stops, through the same limits as any command to zero; a
locomotion policy is given a zero command and walks to a stop. ``0``, the default, holds a command
until the next one, because an in-process driver sets a twist once and steps; a world that runs a
real stack sets the stack's value (``ros2_control``'s ``diff_drive_controller`` ships 0.5 s). Reset
clears the command and its stamp, so no trial starts with the last one's.

**A quadrotor, in three dimensions.** ``quadrotor_controller``'s ``odom`` is 6-DOF in the same frame:
x and y from the spawn point along the spawn heading, ``z`` the altitude, tilt kept, and the twist
in the body frame. A stale velocity command brakes the drone at its altitude setpoint and then holds
where it stopped: a hover. A position setpoint (``target``, ``cmd_pos``) does not expire, since
holding one already is a hover. ``cmd_pos`` is read in the frame its header names: ``odom`` is this
spawn frame, ``world`` or ``map`` (or no frame) the world, and any other frame is refused. The
configured ``target`` is a world position.

Manipulation: an arm on a linear axis
-------------------------------------

A gantry, a ceiling track or a seventh-axis floor rail is a prismatic joint *carrying* the arm base.
``spawn_arm``'s ``rail:`` expresses it, and it is the one thing ``mount:`` cannot: ``mount`` welds the
arm to a body that already exists, while a rail has to introduce the moving carriage itself::

   components:
     - spawn_arm:
         model: ur10e
         prefix: "ur10e_"
         pose:                             # where the axis sits, rolled 180 deg: the arm
           position: {z: 2.6}              #   hangs from the ceiling
           orientation: {roll: 3.14159265}
         rail: {axis: [1, 0, 0], range: [-2.0, 2.0], home: 0.0}
       name: ur10e

What this buys is **kinematic redundancy**: a 6-DOF arm on a rail is a 7-DOF system, so a task pose
has a one-parameter family of solutions and a planner can trade base travel against arm posture.

Three facts other code depends on:

* **The rail is joint 0.** Its MJCF joint and actuator are declared before the arm's, so
  ``arm_controller`` publishes and commands ``[rail_joint, <arm joints...>]`` — matching a URDF with
  the prismatic joint at the root of the chain, which is what MoveIt plans against.
* **``home`` stays the arm's joint vector**; the carriage's start is ``rail.home``. Folding the rail
  into ``home`` would invalidate every per-model default (a 6-value ``ur10e`` home would land on
  ``[rail, j1..j5]`` and leave ``wrist_3`` unset).
* **The carriage and track geoms are visual only.** A ceiling track that collides traps the arm
  against its own support from the first step, and the collision model a planner reasons about comes
  from the URDF/planning scene, not from these geoms. Model real structure as scene geometry.

``roqsim export urdf`` handles such a robot: a jointed root is emitted below a synthetic fixed ``world``
link (``--world-link``), which is the standard URDF spelling for a rail and keeps the fixed root MoveIt
requires. A root body with a **free** joint still becomes a fixed root — a floating base belongs in TF
(``odom -> base_link``), not in the description.

The SRDF is where that base reappears, and ``roqsim export srdf`` reads it off the model rather than
assuming it: a base riding a MuJoCo free joint gets a ``planar`` ``virtual_joint`` (``--base-joint
floating`` for a full 6-DOF one), while a base welded to the world — an arm on a pedestal, or a rail
whose DOF is already a URDF joint — gets none, which is how MoveIt spells a bolted-down robot. Declaring
a virtual joint nothing publishes does not fail loudly; move_group logs ``Missing virtual_joint`` and
never assembles a complete robot state, so ``--base-joint planar`` on a welded model is refused.

Manipulation: the whole MoveIt configuration
--------------------------------------------

``move_group`` needs six files, and the two above are the two a human would call the robot
description. ``roqsim export moveit`` writes all six:

.. code-block:: bash

   roqsim export moveit --world cell.yaml --out cfg/ --tip-site pinch --check

.. code-block:: text

   cfg/
     <arm>.urdf   meshes/     the kinematics, FK-checked against the MJCF
     <arm>.srdf               groups, named states, a sampled collision matrix
     kinematics.yaml          a solver over the chain the SRDF names
     joint_limits.yaml        the kinematic limits that time a geometric path
     moveit_controllers.yaml  which action a trajectory is executed against
     ompl_planning.yaml       the planner -- a starting point, meant to be overridden

The invariant is the same one the URDF export exists for, extended to the rest: **the configuration
MoveIt plans against is derived from the model the simulator loads**, and ``--check`` fails the export
when the two disagree by more than a micrometre.

**Where the meshes are referenced from is a separate question, and ``--check`` does not answer it.**
The default URI is ``file://`` plus the path the export wrote to, which is right where the URDF is read
out of the tree it was generated in and wrong everywhere else: an ament package installs to another
prefix, and a campaign generates the description in one container and plans in another.
``--mesh-package`` and ``--mesh-prefix`` name the consumer's path instead — where the meshes will be
READ — and both exports take them, as alternatives to each other. ``move_group`` does not fail on a
mesh it cannot fetch; it logs the failure, keeps the links without their collision geometry and plans
through them. So an export whose URIs land under a temporary directory warns about it, and ``--check``,
which resolves the meshes in the export's own mesh directory whatever the URIs say, reports that it
measured the geometry rather than the reference.

That matters most for the file that looks least interesting. ``moveit_controllers.yaml`` maps MoveIt's
controller names onto the actions this substrate's *bridge* serves and onto the joint list
``arm_controller`` publishes — so it is read from the ``Endpoint`` objects the controller declared,
not restated. A name written by hand there can be right on the day and wrong after a world renames a
controller, and the failure is that a trajectory is executed against nothing.

Four more answers come off the model rather than from flags, each because getting it wrong is quiet:

* **the joint list and its order** — the ``ArmHandle`` the controller published, i.e. the names that
  reach ``/joint_states``. ``robot_state_publisher`` matches by name, so a list that is right about the
  robot and wrong about the order leaves MoveIt planning from a pose the arm is not in. The
  controller's ``joint_prefix`` is part of those names, so the URDF's joints, the SRDF and
  ``moveit_controllers.yaml`` carry it too.
* **the home posture** — ``data.qpos`` after setup, not the world's ``home:`` key. The controller
  applies that key itself and a ``rest`` stance may overlay it, while MoveIt's start-state bounds check
  runs against the posture the arm is really in.
* **the collapse root** — the lowest common ancestor of every body a ``connect`` or ``weld`` equality
  touches. A closed linkage is exactly what URDF cannot express, and MuJoCo says where one is; collapse
  it and the loop is gone, miss it and the URDF keeps revolute DOFs nothing publishes. A ``joint``
  equality closes no loop: it couples two fingers of an open chain, and the URDF carries it as a
  ``<mimic>`` on the joint that is not commanded.
* **``fix_start_state``** — emitted only for an arm that has a *continuous* joint.
  ``CheckStartStateBounds`` normalizes such a joint onto [-pi, pi], and with this false (its default)
  it reports ``START_STATE_INVALID`` precisely because it had to normalize. A start state that drifted
  a hair past pi is therefore refused rather than wrapped, which surfaces as a phase failing instantly
  right after a phase that succeeded — at a different phase each run. True writes the normalized state
  back into the request; a joint genuinely outside its limits is still refused, by a separate bounds
  check this flag does not relax. A range-limited arm has no such problem and gets no such setting.

**The IK answer is not one of them.** ``kinematics.yaml`` configures MoveIt's KDL plugin, and that is
the one generated file whose content is not a reading of the model: the plugin solves from the seed
state on its first attempt and from a configuration drawn uniformly inside the joint limits on every
attempt after that, until ``kinematics_solver_timeout`` is spent, and takes the first attempt that
converges. The draw is seeded per process from the clock and the number of attempts that fit in the
budget follows the machine, so **one pose is answered by a different arm branch from run to run** --
the elbow the other way, or a joint turned a full revolution where the limits hold that posture twice
-- while everything else the export writes is the same file every time. Each branch is a correct
answer: the tool frame lands where it was asked for, the plan succeeds, and the arm took another
route and stands in another posture. No parameter of the solver constrains it to one branch (its own
are joint weights, ``max_solver_iterations``, ``epsilon``, ``orientation_vs_position`` and
``position_only_ik``), so the export states the fact in the file's header, names there the joints
whose exported limits hold one posture at more than one value, and warns when it writes it. A trial
whose repeatability rests on a pose therefore solves that pose's joint vector **once**, against this
description, commands it in joint space, and reaches further poses by a Cartesian path from the one
the arm is in -- which follows the branch it is already in instead of choosing one. Where a query at
run time cannot be avoided, check the joint vector that comes back against the posture expected
before executing it: a plan that succeeds is not evidence that the answer was the intended one.

**Pass ``--tip-site``.** Without it the arm chain ends at the tool flange, and a goal for the
fingertips has to be written as an offset from there — which multiplies every orientation tolerance by
that lever arm, so 0.15 rad of permitted tilt becomes ±33 mm at the fingers. One cell measured 61 mm of
lateral error against 12.2 mm of jaw clearance: MoveIt had satisfied the goal exactly, and the goal was
about the wrong point. ``--tip-site pinch`` emits a frame link at the gripper's own grasp site (through
a collapsed parent, where such a site usually sits), so a 3 mm position tolerance means 3 mm at the pads.

**Two arms that must move at once.** ``--arm left,right`` describes both as one robot: one URDF with
both chains under a common root, one group per arm, and a group spanning all of them. That last group
is the point of it — a plan for it is a single trajectory through both arms' joint space, so each
arm's motion is checked against where the other *is* at that instant rather than against where it was
before it started. It deliberately gets **no** IK solver: KDL solves a single serial chain and this
group is several, so a solver there would load and then fail every pose request; reach a pose through
one arm's own group, and use the combined group for joint-space planning. One flat namespace has to
hold both arms, so their links and joints keep each arm's MJCF prefix — and since joint names are the
controller's, not the description's, each arm's ``arm_controller`` needs ``joint_prefix:`` set to that
same prefix. An arm publishing unprefixed names is refused rather than renamed, because those names
are what reaches ``/joint_states`` and what a trajectory point carries. Every check above runs per arm:
a second arm whose chain is short by a joint, or whose home disagrees with the simulator, fails as
loudly as the first.

**More than one planning pipeline.** ``--pipelines ompl,chomp`` writes a ``planning_pipelines.yaml``
naming them for ``move_group`` and saying which one a request that names none gets; with the default
single pipeline neither that file nor the selector is written, because there is nothing to select. Any
name MoveIt can load is allowed — the list is open, so a pipeline this exporter has never heard of
costs nothing — but each one's planner package has to be installed where ``move_group`` runs, or the
pipeline fails to *load* at start-up rather than failing the request that uses it.

Only ``ompl_planning.yaml`` is written. Its ``projection_evaluator`` names joints this model has,
which is what makes it derivable; an optimizer's cost weights are not — they are the operating point
of a minimisation, which is the experiment's decision, and a table of them emitted here would be the
exporter making it. Every other pipeline therefore takes MoveIt's own packaged config (the config
builder falls back to ``moveit_configs_utils/default_configs/<name>_planning.yaml``) until the
experiment puts a file of that name on the config path it reads.

Use this for a comparison **across** pipelines, where the planners are different plugins with
unrelated parameter files and a trial picks one per request through ``MotionPlanRequest.pipeline_id``;
comparing planners *inside* OMPL is another entry in ``ompl_planning.yaml`` and needs none of it. One
thing to settle before designing such a comparison: **CHOMP accepts joint-space goals only.** It
rejects a goal with no joint constraints, or with any position or orientation constraint, as
``INVALID_GOAL_CONSTRAINTS``, so a trial that sets a pose target fails every CHOMP request outright —
which reads like a planner performing badly rather than one that was never given a goal it could take.
Solve the IK and send joint goals, or leave that pipeline out of a pose-goal comparison. The export
warns about it, and ``planning_pipelines.yaml`` says so in a comment.

What it does **not** write is a ``planning.yaml``. The planning frame, the group name and the gripper's
units belong to whatever node drives the trial, and that is the experiment's file, not the substrate's.

Manipulation: the world the arm stands in
-----------------------------------------

Those six files describe the **robot** and nothing else, so the world the simulator loads and the
world the planner reasons about are disjoint: the bench the arm is bolted to, the cabinet it opens
and the wall beside it are invisible to ``move_group``, which plans straight through them, and the
simulator resolves the contact afterwards. There is no error and no warning — the symptom is a plan
that looks fine and an arm that drives into furniture.

``--scene`` writes the other half from the same compiled world, as a seventh file::

   roqsim export moveit --world cell.yaml --out cfg/ --tip-site pinch --scene
   # cfg/planning_scene.yaml

It is a ``moveit_msgs/PlanningScene``, in YAML a bring-up node fills the message from directly, and
it is a **diff**: applying it (``/apply_planning_scene``, or a ``PlanningScene`` publisher) adds the
world's objects and states nothing about the robot. A non-diff scene replaces everything in it, the
robot state included, so applying one would hand the planner a robot at all-zero joints.

**One object per static body, at that body's pose, carrying the primitives it is built from.** An
``industrial_table`` is one object called ``industrial_table`` holding its top and four legs, so a
trial allows, pads or removes *the bench* rather than five unrelated shapes. Geoms hanging directly
off the world body — the room's walls — are each their own object, because one object holding every
wall could not be padded a wall at a time. Poses are written in the frame ``move_group`` plans in:
the URDF's root link, which is the arm's own base and not the world origin.

**What it leaves out is reported by name, in the log and in the file itself**, because a missing
obstacle is exactly the silent failure the flag exists to end:

* **Anything with a degree of freedom** — a ``motion: physics`` prop, a ``motion: driven`` obstacle,
  a pedestrian, another robot's links. Its pose at export time is not where it will be. Note the
  default: ``spawn_model`` gives a prop a free joint unless told ``motion: static``, so scenery meant
  for the planner has to say so.
* **Visual-only geometry** (``contype``/``conaffinity`` both zero). The simulator does not collide
  it, so a planner that did would refuse motions the robot can make.
* **Mesh geoms.** MoveIt takes a mesh as explicit triangles and MuJoCo collides one as its *convex
  hull*, so neither is a shape the two engines agree on — and they disagree most exactly where a hull
  fills the span a trestle or a shelf exists to leave open. A prop for a planning scene carries
  primitive collision geoms behind its visual mesh, which is what ``roqsim assets collision``
  measures.
* **Plane geoms.** A MuJoCo plane is infinite and the robot stands on it, so a half-space in the
  scene puts the start state in collision and every request is refused before it is planned.
* **Ellipsoid, height-field and SDF geoms** — ``shape_msgs/SolidPrimitive`` has a box, a sphere, a
  cylinder and a cone, and none of those is any of these. A capsule is *not* in this list: it is
  exactly a cylinder and two spheres, and one object holds all three.

A robot that is **not welded down** is refused rather than written: its base rides a free joint, so
MoveIt plans in a frame TF provides, a prop's pose is fixed in the world, and the offset between the
two is a run-time quantity. Publish that scene from the stack, against the frame TF gives it.

The export also says which objects **touch the robot** at the posture the simulator starts in.
``CheckStartStateCollision`` refuses a request whose start state is in collision, so an arm bolted to
a bench that is also a collision object plans nothing at all — which reads like a planner that will
not work rather than like a scene saying the arm is inside its own furniture. Allow the pair, pad the
object back by more than the approach clearance, or leave it out; the export names the pair and
leaves the choice where it belongs. MuJoCo reports no *contact* for it, since both are welded to the
world, so only a distance query finds it.

**This is the named-object route, not the only one.** A depth sensor feeding MoveIt's octomap updater
already carries what is *in view* to the planner as occupied voxels — ``realsense_d435`` with
``points: true`` is that path, and it sees whatever shape a thing has and follows it as it moves.
What voxels cannot be is *named*: attached to the gripper, allowed against a link, padded, or removed
when the trial picks the part up. The two compose. MoveIt's sensor filter removes the robot's own
links and what is attached to them from the incoming cloud, not the world's collision objects, so a
prop that is both declared and in view is carried twice — conservative, and not wrong.

Manipulation: what a contact task needs
---------------------------------------

**Driving one from outside.** A Cartesian controller takes its setpoints as topics, named the way
the controllers that do this job on a real arm name theirs -- ``<controller>/target_wrench`` and
``<controller>/target_frame``, with ``<controller>/current_pose`` coming back. Its *identity* is
what decides its law, as it is under ros2_control, where what a controller does is settled by which
one is loaded rather than by a mode key:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - ``controller_type``
     - what runs
   * - ``cartesian_motion_controller``
     - pose tracking only, blind to contact
   * - ``cartesian_force_controller``
     - the wrench loop, no stiffness and so no equilibrium
   * - ``cartesian_compliance_controller``
     - both, with per-axis stiffness

An axis given **zero stiffness** stays under pure force control while the others track the commanded
frame. That superposition is the point: it is how a task-space motion is layered on a running force
loop on real hardware, which means the thing driving that motion is an ordinary **publisher** rather
than a second controller. Two controllers cannot claim the same joints, so an experiment that ships
its search or its scan as a "controller" is writing something that cannot run on the arm -- ship a
node that publishes ``target_frame`` instead.

**A streamed frame is tracked, not trailed.** A node that publishes ``target_frame`` as a moving
setpoint -- a path sent one pose at a time -- is driving a goal with a velocity, and a law that only
closes on the pose error follows it a steady distance behind: ``v / kp`` for the motion controller
(25 mm at 50 mm/s and the default ``kp`` of 2 /s), ``D v / C`` on a stiff axis of the compliance
controller. ``feedforward`` (default ``auto``) commands the goal's own velocity alongside the
correction, ``twist = v_goal + kp (x_goal - x)``, and damps the compliance law on velocity *relative*
to the goal's; a zero-stiffness axis is under force control and is given nothing to follow.

.. code:: yaml

   - cartesian_admittance:
       controller_type: cartesian_motion_controller
       feedforward: auto          # auto | supplied | off
       feedforward_window_s: 0.2  # goals further apart than this are not a stream

``v_goal`` comes from one of two places, and which one is a choice about the caller:

* **Supplied with the goal**, by an in-process caller that knows it:
  ``CartesianHandle.set_goal(pos, quat, twist=[vx, vy, vz, wx, wy, wz])``, world frame. Used under
  ``auto`` and ``supplied``. ``target_frame`` is a ``PoseStamped``, as on the real controller, so a
  ROS client cannot supply one.
* **Estimated from the stream**, under ``auto``, by differencing successive goals over sim time. Per
  axis it takes the smaller of the last two arrival-to-arrival velocities where they agree in sign,
  and zero where they do not, so a goal that *jumps* -- a new stationary goal, or one displaced goal
  in a stream -- feeds nothing forward while a steady stream is fed forward in full. Goals further
  apart than ``feedforward_window_s`` are waypoints rather than a stream and feed nothing forward;
  a feedforward lapses once the next goal is half an interval overdue, so a stream that stops leaves
  the arm to settle on its last goal.

A goal commanded once, or re-sent unchanged, commands exactly what it did without a feedforward;
``feedforward: off`` is the proportional-only law for a stream too. The twist is clamped to
``max_linear_vel`` / ``max_angular_vel`` either way.

**The lag is observable.** ``<controller>/tracking_error`` (``std_msgs/Float64``, metres) is how far
the controlled site is from the pose it tracks -- the commanded ``target_frame`` or, before one, the
pose the controller took the arm at. An in-process caller reads the full error, rotation included,
and the feedforward in use through ``CartesianHandle.read_tracking_error()``.

**Zeroing is not optional.** The sensor reads everything below the cut, so an arm starts from the
weight of its own wrist -- and a force controller has no stiffness and therefore no equilibrium
anywhere, so an untared tool sinks at that force over the damping for as long as the trial runs.
Tare through the service (see "Gravity and tool mass" below) before commanding anything.

**A limit that stops the trial** is ``force_limit``: a measured wrench magnitude above a threshold
latches, reports, releases whatever was driving the arm and asks the driver to stop. Named for the
capability rather than for one vendor's word for it, with that word supplied by ``reports_as``. It
is not a controller and does not pretend to be one -- on a real arm a stop of this kind comes from
the controller box and is surfaced through the vendor's status interface, so reporting it as a
controller switch would put a fiction in a results table's failure-mode column.


``contact_monitor`` (above) treats contact as the failure, and ``model_override`` (above) can take a
contact away on command. A contact-rich manipulation task inverts both: contact *is* the task, and the
measurement is the wrench, not the trajectory. Five plugins make
that chain, and they are listed in a world in this order because each needs the previous one's
blackboard handle. The sensor and the control law belong to the arm, so they sit in its
``components:`` and need no key naming it::

   - spawn_arm: {model: ur5e, prefix: "ur5e_"}
     name: ur5e
     components:
       - force_torque: {site: fts_site, frame: world}
         name: ft
       - cartesian_admittance: {ft: ft, controller_type: cartesian_force_controller, site: tool_site}
   - peg_in_hole.py:PegInHolePlugin: {arm: ur5e, clearance: 0.001, hole_pos: [-0.49, -0.13, 0.0]}
   - insertion_task.py:InsertionTaskPlugin: {arm: ur5e, ft: ft, target_pos: [...]}

**Read the refs, not the order.** Three are named — ``spawn_arm`` and ``cartesian_admittance`` from
``roqsim_manipulation``, ``force_torque`` from ``roqsim_sensors`` — and resolve through entry points because
they are substrate: an arm, a sensor, a control law. Two are paths, and ship with the experiment: the
bored block whose clearance is the experimental variable, and the trial protocol built around it.

That division is the general one. The substrate owes a cell the *mechanism* — mount an arm, measure a
wrench, close a Cartesian loop. What is being inserted into what, and what counts as having inserted
it, is the experiment's to state.

Four things decide whether such a world measures anything at all:

* **Where the sensor cuts.** A site force sensor reads the wrench the site's body receives from its
  parent -- that body and everything below it -- so the tool must hang **below** it. A tool on any
  other branch contributes nothing: no weight, no push, no contact, which looks like a well-behaved
  controller, not like a broken world. The ``ur5e`` model ships ``fts_site`` (the cut, on its
  sensor stack ``tool0``) and ``tool_site`` (the stack's outer face, further out), and its manifest
  declares ``tool_site`` as where ``spawn_arm``'s ``end_effector:`` mounts a tool by default -- its
  bare ``attachment_site`` is on the flange *beside* the stack, where a tool reads as 0 N at
  ``fts_site``. Every arm model with a free mount declares its site the same way
  (``end_effector: {site: ...}`` in its manifest), and ``force_torque`` refuses a sensor on an arm
  whose mounted tool is outside the subtree it reads -- see that plugin's docstring.
* **Gravity and tool mass.** With gravity on and a realistically-massed tool, any metric that
  integrates force is dominated by the tool's own weight. Zeroing is a command, as it is on real
  hardware: ``force_torque`` exposes a ``tare`` service (``std_srvs/Trigger``, the analogue of a
  driver's ``zero_ftsensor``), ``WrenchReader.tare()`` for an in-process controller, and
  ``tare_at_s`` for a world that wants it done once at a stated time. Prefer a command -- a time
  has to stay in step with the scenario's own timing, and fires mid-approach if that slips. All
  three forget the offset on ``reset``, so a repetition really is one.

  **A tare is not gravity compensation.** It cancels the load at *the pose it was captured at*,
  exactly as the zero button on a real sensor does: the tool's weight is fixed in the world frame
  while the sensor frame turns with the tool, so rotating after taring brings the weight back. Tare
  per approach on a tool that turns. Where an experiment needs a wrench that is clean at every pose,
  ``sim.gravity: [0, 0, 0]`` or a near-massless tool remain the honest answers.
* **The controller's plant, not its gains.** ``cartesian_admittance`` closes a loop around
  ``arm_controller``'s position servo, which is stiff. Admittance gains taken from a system with a
  soft joint controller will oscillate and diverge on contact. Tune against a stability criterion
  fixed in advance, and record the result as a calibration — the ``ur5e`` model is the worked
  example, including the sweeps. Where the *plant itself* is what a reconstruction has to match, the
  spawn's ``actuators:`` block states it: ``control: impedance`` with the joint stiffness and damping
  the reference used, in place of the model's own servo. That is a property of the experiment rather
  than of the arm, so it belongs in the world and not in the shared MJCF — see :ref:`architecture`,
  "Actuator overrides", and note that a cell running at zero gravity gets identical physics from
  ``impedance`` and ``position``.
* **Whether a flex is in the contact.** MuJoCo's site sensor does not see a contact with a flex: a
  probe pressed into a soft block reads its own weight, however hard it presses, and a soft pad on
  the tool loses every contact it makes, while the flex's weight and elastic reaction still arrive.
  ``force_torque`` adds those contacts back (:class:`roqsim.flex.FlexContactWrench`), so a soft tool
  pressing a table and a rigid tool pressing a soft object read what a sensor at that cut measures.
  A flex lying partly inside the sensed subtree is refused, since its contacts cannot be split
  across the cut -- the measurement is in the plugin's docstring.

A trial plugin of this shape — approach → act → succeed/timeout/abort → write — publishes its
outcome when it resolves, and the scenario, which owns the end of the run, conditions on it; run
standalone under ``roqsim sim`` it also calls ``ctx.request_stop()``, so a hand-run trial ends when
it resolves instead of being padded to a guessed ``--seconds`` (see :ref:`architecture`, "Who ends a
run"). Two rules are worth copying from a trial-protocol plugin: give it
an explicit failure condition as well as a success one (a trial that can only succeed cannot produce a
success *rate*, it can only hang), and write the raw observable rather than the metric, because a
force-energy definition belongs to the analysis where it can still be argued with.

Publish the outcome as an ``out`` endpoint on the entity the trial is about, and the scenario
keeps it in a variable with ``entity_monitor(entity: 'ur5e', value: 'trial.resolved',
target_variable: resolved)`` and waits on it (``wait resolved == true``, then ``emit end``), with
a ``timeout`` as the bound. Give the endpoint a ``ros2`` hint whose ``field`` is the outcome, as
``force_limit`` does with ``tripped``: that field is what travels over ROS and what a bare
``value: 'trial'`` reads, on both transports.

Manipulation: what a grasping world needs
-----------------------------------------

Four things have to line up before an object can be picked up, and three of them are opt-in because
they cost something a navigation world should not pay:

1. **A movable object.** ``motion: physics`` — the default — adds a ``<freejoint/>``, registers the
   joint as the entity's ``base_joint`` (which is what ``simulation_interfaces``' ``SetEntityState``
   requires to re-seat it), and re-seats it on ``reset`` so repetitions of a trial really are
   repetitions. Pair it with ``publish_tf: dynamic`` — nothing else publishes a movable body's pose.
   ``graspable_box`` is the reference prop, sized and contact-tuned for a parallel gripper.
2. **Solver effort.** ``sim: {noslip_iterations: 10}``. Without it a firmly held object creeps out of
   the jaws; see "Solver options" in ``architecture.rst`` for the measurements. A world with a flex
   that has elasticity or passive contact cannot have it: such a flex runs under the ``discrete``
   integrator, where MuJoCo supports no noslip pass, so roqsim refuses the combination before
   compile (same section).
3. **Scoped actuator ownership**, if the arm shares its entity with anything else. ``arm_controller``
   claims every joint actuator matching the entity prefix by default, which is right for a standalone
   arm and wrong for a humanoid or a mobile manipulator — it then also claims the legs or the wheels and
   fights their owner, writing position targets into what may be torque actuators. Give it ``joints:``
   (and ``gripper_actuator:``, which cannot be inferred once one entity carries two grippers), and each
   controller also reports only its own joints, so several can share one ``/joint_states`` topic.
4. **``mass`` / ``friction``** on the spawn, if either is a factor you want to vary — they are ordinary
   world-YAML keys, so an ordinary parameter sweep varies them and needs no new
   variation plugin. ``mass`` works whichever way the prop's MJCF states its mass: geoms with a
   ``mass``, geoms with only a ``density`` (MuJoCo's 1000 kg/m³ when neither is given), or an
   ``<inertial>`` on the root body. It scales them all by one factor, so the split between geoms
   stays, and a visual geom with ``mass="0"`` or ``density="0"`` stays massless. The rescaled prop
   is compiled and must weigh what was asked, or the spawn is refused; so is a prop that weighs
   nothing. What is scaled is the root body (plus any flex it owns), not bodies hinged below it.

``unitree_g1_dex1``'s manifest is a worked example of (3): three ``arm_controller`` instances on one
entity -- one per arm, each owning its seven arm joints and its own Dex1 gripper, and a
``waist_controller`` on the three waist joints -- alongside ``g1_locomotion`` on the twelve leg
motors.

Two more if the target **moves** (dynamic grasping):

5. **A conveyance, not a mover.** ``prop_trajectory`` (in ``roqsim_assets``) carries the object along a
   prescribed 2-D path by friction, on force-driven slide joints. Reach for it rather than ``moving_box``
   or ``walker``: both are **mocap**, and a mocap body has no velocity in MuJoCo's dynamics, so friction
   against it transfers no tangential force — it will slide out from under the object it is supposed to
   be carrying while staying in contact. Mocap blocks; a driven joint carries.
6. **A velocity command path**, if the controller is reactive. Resolved-rate and QP whole-body
   controllers emit joint *velocities*, and this plugin's actuators are position servos, so
   ``arm_controller``'s ``velocity_commands: true`` integrates ``target += qd·dt`` into the held target
   (clamped to the joint range, with a ``velocity_timeout_s`` watchdog so a dropped stream cannot leave
   the arm drifting). Position servos are kept deliberately — a MuJoCo ``<velocity>`` actuator sags under
   gravity at zero command. Be aware of what that costs a *metric*: the achieved profile carries the
   servo's own dynamics, so where end-effector acceleration is the measured quantity, check the tracking
   error and report the gains as part of the setup.

An arm carried by ``spawn_robot`` also needs ``arm_controller``'s ``rest`` stance: a robot spawn sets
the base pose and no joint stance, so the arm falls back to ``qpos0``. For the Panda that is not neutral
but an actively bad pose — its ``link5`` and ``hand`` collision geoms overlap by 0.030 m at all-zeros.
``rest`` seeds the spawn ``qpos`` *and* the held target by joint name, and re-seats on reset so repeated
trials start identically. ``frankie``'s manifest is the worked example of (6) and ``rest``.

**Motion limits.** ``arm_controller``'s ``max_velocity`` and ``max_acceleration`` (a scalar, or
``{joint: value}``) turn every position command into a trapezoidal ramp of the held target instead
of a step the servo takes as fast as its force range allows. Set them where a step is wrong: a lift,
a gantry, a mast, a joint carrying a load that must not be thrown. They are off unless set, and no
bundled model sets them, because an MJCF declares no joint velocity limit to default from; take the
values from the source -- the URDF's ``<limit velocity=>`` and the vendor's ``joint_limits.yaml``.
A robot whose drives always limit carries them in its manifest's ``arm_controller`` entry; a world
overrides them per key there, and ``max_velocity: null`` lifts one. Give the planner the same
numbers (``roqsim export moveit --max-velocity … --max-acceleration …``): a trajectory faster than
the limits arrives late and is graded by ``goal_time_tolerance``. The module docstring of
``roqsim_manipulation.plugins.arm_controller`` has the profile and what each command path does.

**A planned trajectory, in-process.** A plugin that plans a whole motion -- a time-optimal profile, a
strike, a replayed demonstration -- hands it to ``ArmHandle.follow_trajectory(names, times, positions,
velocities, accelerations)``. The controller samples it on simulated time every step (quintic between
knots carrying accelerations, as ros2_control's controller does), holds the last knot, and gives way
to any other command. Unlike the bridge's ``follow_joint_trajectory`` handler, which samples the
trajectory on simulated time but from a ROS thread whose setpoints reach the physics thread through a
queue, so that which step a setpoint lands on depends on scheduling, this is deterministic in a
stepped run. A position servo handed only the positions
trails them at speed by ``d·qd/p``; ``trajectory_feedforward: velocity`` cancels that, and ``dynamics``
also adds the inverse dynamics, so a joint swept at a real arm's speed limit tracks to a hundredth of
a degree. Where tracking is part of what a trial measures, still report the gains and the feed-forward
with the setup. The same handle commands a gripper in process, as a GripperCommand would:
``ArmHandle.set_gripper(position)`` and ``set_gripper_max_effort(newtons)``.

**Planning in process, without ROS** (``roqsim_manipulation.planning``). For a fixed arm in a cell,
the planning can run on the world itself rather than on a planning scene described a second time:

- ``ArmKinematics`` -- forward kinematics, the Jacobian and damped-least-squares IK of a site,
  seeded and staying on the branch nearest the seed; an unreachable target raises ``IKError``.
- ``CollisionChecker`` -- a copy of the model and data as they stand now (doors where they are, parts
  where they lie), the arm and the parts it holds (``hold(body, data)``; ``release(body, data)`` leaves
  a part where the world has it) checked against everything within a clearance, with allowed pairs for
  a grip or a support. IK's restarts draw from the ``rng`` a call passes.
- ``plan_path`` -- RRT-Connect then shortcutting, every segment checked; ``cartesian_path`` -- a
  straight line of the site, for an approach into a fixture.
- ``time_parameterize`` -- time-optimal timing along the path under per-joint velocity and
  acceleration limits (reachability analysis, as TOPP-RA), retimed slower when the torques it needs,
  by inverse dynamics with the payload (``ArmDynamics``), exceed a fraction of the drives' limits.
  Its knots go straight to ``follow_trajectory``.
- ``pose_margins`` -- a pose's distance to each joint limit, its singularity measures (the wrist, elbow
  and shoulder by name for an arm of the UR kind) and its static
  torques against the limits; ``roqsim arm margins RECORDING --arm … --site … --at …`` reports them
  for a recorded run with the peak torques over it. ``HoldMonitor`` -- whether a part is held, by its
  pads' contacts and its drift relative to the site.

Everything random draws from the generator it is given, so a seeded run plans the same paths.

Scoring the trial, not self-reporting it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A trial's **verdict belongs to the experiment**, not to the substrate — deciding what counts as
success is the thing the experiment is for. ``tiago_pick``'s ``pick_place_metrics`` is the
reference implementation, and the pattern generalises even though the plugin is not shipped here:

.. code:: yaml

   - pick_place_metrics:
       target: parcel
       grasp_links: [gripper_fingertip_left_link, gripper_fingertip_right_link]
       container: dropbox          # omit to score a pick alone
       lift_check: 0.05            # m the object must rise ...
       hold_s: 5.0                 # ... and stay held, both pads on it
       metrics_out: metrics.csv

It reports ``picked`` (lifted and *stayed* held through a dwell, with a
``contact_debounce_s`` tolerance so a momentary loss of one pad is not a slip), ``placed`` (came to
rest inside the container and supported by it), and ``success``. Nothing in it knows what arm,
gripper or base it is watching — the gripping links are named in config — so the same rule scores
different platforms.

What matters structurally is not which *package* holds it but which *side* it sits on: the verdict
must be on the SIM side, out of reach of whatever is driving. Two reasons:

* **Comparability.** When an in-process phase machine and an external MoveIt node solve the same
  trial, each scoring itself makes the comparison partly a comparison of two verdicts.
* **Observability.** Contact state is not on the ROS graph, and neither is "resting inside the box":
  a client can see the object's TF, but a parcel balanced on the rim looks identical to one on the
  floor of the container.

A driver that wants to react to a slip reads ``held()`` and decides for itself — the observer
reports and never terminates. Keep the rule platform-agnostic anyway (name the gripping links in
config rather than hard-coding them): that is what would let it move up into the substrate the day a
second experiment scores a pick.

Manipulation: where a workpiece lives
-------------------------------------

The substrate ships **robots**, not the things they work on. A bored block whose clearance is swept
at 0.1 mm, or an intersecting-pipe weldment whose dimensions were chosen because the paper never
stated its own, is one experiment's geometry: reused by nothing, and installed by everyone if it sits
in a family package. So a workpiece ships with the experiment that defines it, and there is no
special mechanism for that — it uses the two doors any downstream package uses:

* an ``roqsim.models`` entry point naming a module with ``MODELS_DIR``, after which
  ``spawn_model: {model: my_workpiece}`` resolves by bare name;
* a **path-loaded plugin** (``my_workpiece.py:MyWorkpiecePlugin``, relative to the world file), for a
  workpiece whose geometry does not exist until the world configures it — a fit expressed as a
  number, or goal poses derived from the same definition as the shape they lie on. No entry point,
  no install, no wheel: the world and the plugin travel together.

What the substrate owes such a cell is the arm, the sensing, the control law and the trial
machinery — all of which are addressed by name and none of which know what is being welded or
inserted.

Machines: one interface for what does something
-----------------------------------------------

A machine is one entity's own procedures -- a press's stroke, a door's opening, a belt's run -- and
every machine looks the same from outside, so a cell, a scenario, the control socket or a client
drives any of them the same way: through the handle under ``machine:<name>``. What a machine is, and
where the line to a scenario runs, is :ref:`machines-and-scenarios` in the architecture.

.. code-block:: python

   press = ctx.blackboard.require("machine:press_1")
   seq = press.start("stroke", show="hole")      # refused at once while busy
   ...                                            # one step later it runs
   status = press.status()                        # MachineStatus(seq, program, finished, error)
   if status.seq == seq and status.finished:
       assert status.error == ""                  # "" done; else the failure or "cancelled"
   elif status.seq > seq:
       ...                                        # another start followed this one
   press.cancel(seq)                              # this start only; 0 once it has ended
   press.start("stroke", token="mine")            # a token of the caller's own ...
   press.cancel(token="mine")                     # ... cancels it before its number is known

``roqsim plugins describe <machine>`` lists its ``programs`` with their parameters, and the handle's
``start``, ``status`` and ``cancel`` are endpoints of the machine's entity: ``roqsim call
press_1/start '{"program": "stroke", "args": {"show": "hole"}}'`` over the control socket, and
``roqsim call press_1/cancel '{"seq": 3}'`` (or ``'{"token": "mine"}'``) cancels that start and no
other; with neither, whatever is pending or runs. A program cannot take an argument named
``token``: that is the start's own. Every program run is an event timeline on the run's events
(``program_start``, the program's steps, ``program_end``).

``roqsim_assets`` ships the machines ``door`` and ``conveyor``, and two examples of a machine
package, ``press`` (a guard door interlocked with a three-phase stroke) and ``sliding_door``. Three
example worlds in ``roqsim_assets/src/roqsim_assets/worlds/`` -- ``press_demo``, ``sliding_door_demo`` and
``light_barrier_demo`` (the conveyor stopped by a ``zone_trigger``) -- each run one cycle of a
scenario from ``roqsim_assets.scenarios``. ``DoorForWhoComes`` watches the zone while the door
closes: someone entering it, or the close ending in a stall, cancels the close and opens the door
again, and it closes once the zone is empty. ``StopAtBarrier`` reads the belt's speed each time it
stops the belt and runs it again at that speed once the part is gone.

A controllable ``door`` is driven over ROS too: its ``openness`` topic and its ``openness_goal``
action (``control_msgs/GripperCommand``) each replace what the door is doing with ``move_to``, and
``openness_state`` publishes where it stands; every endpoint of a door is named for its openness, as
a conveyor's ``speed`` stream is for its speed. An ``openness``
equal to the openness last commanded -- through a port, or through a handle's ``start`` the physics
thread has not applied yet -- changes nothing while the door moves there or stands there. The action
is the bridge's generic 1-DOF handler (``roqsim_ros_bridge.actions.gripper_command``), which asks
its producer, through the endpoint's hints, how to grade a goal and does not look at what the
producer is: ``reach_tolerance`` is how near counts as ``reached_goal`` (0.005 unless stated; a door
states 0.02, the band its programs end in, so ROS and ``status()`` agree), and ``on_timeout`` is what
a goal still moving at its ``timeout`` ends as -- ``succeed``, with neither ``reached_goal`` nor
``stalled`` set, unless stated (an arm's gripper), ``abort`` for a door, whose ``timeout`` is a full
swing at its ``speed``, ``stall_timeout`` and 5 s. The decision is
``roqsim_ros_bridge.gripper_policy``, free of ROS imports.

Writing a machine
~~~~~~~~~~~~~~~~~

Subclass :class:`roqsim.machine.MachinePlugin`, declare what it drives, and write each program as a
generator method marked ``@program``. Each ``yield`` is one physics step::

   from roqsim.machine import MachinePlugin, program

   class GatePlugin(MachinePlugin):
       """Machine: a gate on a slide that opens and closes."""

       ACTUATORS = ("leaf",)           # position actuators, after the machine's prefix
       HOME = {"leaf": 0.0}            # a world's `home:` overrides

       def build(self, spec, ctx): ... # the model, from the config
       def configure(self, ctx):
           self.register_entity(ctx, body=self.config.get("prefix", "") + "gate")
           super().configure(ctx)      # resolves ACTUATORS and home, publishes the handle

       @program
       def open(self, speed: float = 0.3):
           """Slide the leaf open."""
           yield from self.move("leaf", 1.2, speed=speed, event="opening")
           yield from self.until_stopped("leaf")

What a program has:

- ``self.set(name, value)`` and ``self.ramp(name, value, speed)`` -- at once, or at ``speed`` in the
  joint's unit per second; a target outside the actuator's range fails the program, naming the
  machine, the actuator and the range; ``yield from self.move(name, value, speed=None, event=None,
  timeout=None)`` does either and waits until reached;
- ``yield from self.until(cond, timeout=None)``, ``self.until_reached(*names, timeout=None)``,
  ``self.until_stopped(*names, timeout=None)`` (reached and at rest: what an interlock waits for),
  ``self.wait(seconds)``. A joint that has not arrived ``timeout`` seconds after its target did --
  by default the machine's ``MOVE_TIMEOUT``, 5 s unless the class sets another -- fails the program,
  naming the machine and the actuator, so an obstructed joint never hangs a program silently. A
  loaded joint has arrived when it settles short of its target by its servo's standing offset. That
  offset covers gravity and springs on the joint's own bodies, not a load carried through a contact,
  such as a part resting on a lift, nor joint friction: such a machine's ``REACHED`` or stiffness has
  to allow for it;
- a program yields nothing and waits on a helper with ``yield from``; a bare ``yield self.move(...)``
  stops the run, as a defect does;
- ``self.step(name, **fields)``, an event for a named step; ``self.fail(reason)``, the program's own
  failure, reported in ``status()``. A failed or cancelled program stops the machine where it is:
  each actuator is held where its joint stands (its servo's standing offset under load kept), and
  each setpoint keeps its value;
- ``self.value(name)``, ``self.goal(name)``, ``self.position(name)``, ``self.reached(name)``,
  ``self.at_home(*names)``. A program runs in ``post_step``, so ``position``, ``reached`` and
  ``at_home`` -- and every wait built on them -- judge the instant that step's outputs describe
  (``ctx.step_start``: its start, its end under rk4); a program reading a joint itself
  reads ``ctx.step_start.qpos``/``qvel`` too (architecture §2, "One instant per step").

``SETPOINTS = {"speed": "m/s"}`` declares a quantity the plugin applies itself -- read
``self.value("speed")`` in its ``pre_step`` after ``super().pre_step(ctx)`` -- that ramps, homes and
is waited on like an actuator. ``NEEDS = {"feeder": "machine:feeder_1"}`` names a handle the
machine requires; it is resolved at every reset and refused naming the key when nothing published it.
``ready_when()`` states a precondition beyond "not busy" (a press ready only with its ram up).

An actuator a machine drives is a plain ``<position>`` servo with a unit gear; a motor, a velocity
servo, an ``<intvelocity>`` or a geared servo is refused at configure, naming the machine and the
actuator. A program's arguments are checked against its annotations, whether they are strings
(``from __future__ import annotations``) or types, unions with ``None`` included.

A machine whose model is an MJCF file of its own is placed with ``spawn_model`` and its controller
nested under that entry, a ``MachinePlugin`` without ``build`` that sets ``registers_entity = False``:
it drives the spawned model's actuators under the spawn's prefix and publishes its handle as
``machine:<spawned entity>`` (:ref:`machines-and-scenarios`).

Each machine takes ``home:`` and ``on_error:`` in its config besides its own keys. ``home:`` is
the only place a world states where a machine stands at the start: a belt's start speed is
``home: {speed: 0.2}``, a door's start openness ``home: {openness: 0.5}``; a ``speed`` key is only
ever a rate (a door's hinge speed, a sliding door's leaf speed). A machine whose start state is a
quantity of its own rather than an actuator declares it in ``HOME_KEYS = {"openness":
"fraction"}`` and maps it onto what it drives in ``home_targets(home)``; its ``home:`` then names
only those. A key that stated a start state outside ``home:`` goes into ``START_KEYS`` (old key ->
new form), and the world is refused when it loads, naming the new form. A transport
endpoint of the machine's own whose command means "this is the target now" calls
``self.preempt(program, **args)``, which cancels whatever runs; the handle's ``start`` never does.
A machine that compares such a command with what it was commanded last records each start in
``start_accepted(program, args)``: the base calls it, with its lock held, when a start is accepted,
on the thread that made it, a step before the physics thread applies a handle's start. It touches
neither the model nor the handle. The ``door`` records its target there, so an ``openness`` back to where
it stood, sent right after a handle's ``start("open")``, is not taken for a repeat.

Writing a scenario
~~~~~~~~~~~~~~~~~~

The scene around the machines -- who acts when, who waits for whom, what a presence leads to -- is a
scenario, in OpenSCENARIO or in Python. A Python scenario subclasses
:class:`roqsim.scenario.ScenarioPlugin`::

   from roqsim.scenario import ScenarioPlugin

   class PressDemo(ScenarioPlugin):
       """Scenario: place a strip in the press and punch it."""

       NEEDS = {"press": "machine:press_1"}

       def program(self):
           yield from self.set_entity_state("strip_1", {"position": {"x": 0.0, "y": 0.0, "z": 0.8}})
           yield from self.run(self.press, "stroke", show="hole", hide="plain")
           self.event("punched", part="strip_1")

and is placed after the machines it drives::

   components:
     - press: {...}
       name: press_1
     - "my_cell.scenes:PressDemo": {stop_at_end: true}
       name: demo

The helper: ``run``, ``start``, ``spawn``, ``join``, ``first``, ``navigate``, ``until``, ``wait``,
``entered``, ``left``, ``dwelled``, ``set_entity_state``, ``event`` (:mod:`roqsim.scenario`). ``entered``,
``left`` and ``dwelled`` wait on a ``zone_trigger``'s handle and take a ``timeout`` as ``until``
does. They read who is inside now, so a scenario goes after the zones it waits on; ``entered`` and
``dwelled`` with ``since`` (a sim time) also count an entity that has come and gone since then.
``dwelled`` on a zone whose ``dwell`` is 0, which reports no dwelling, is refused. ``set_entity_state`` takes a
pose as a world file writes one:
``x`` and ``y`` required, a missing ``z`` the floor (0.0, as ``spawn_model`` places a pose without
one), the orientation as a quaternion or ``roll``/``pitch``/``yaw``; anything else raises
``roqsim.pose.PoseError`` naming what is wrong, a NaN or an infinity included. A ``start``'s error
reaches whoever waits on its task with ``join`` or ``first``, so a ``try`` around the join catches
it as around ``run``; ``join`` raises as soon as one task fails, and the others go on. The scene does
not end before a task has, unless it was spawned with ``background=True``, for one that never ends by
itself, and a start's error nobody joined then stops the run. A failed start emits ``start_failed`` in the step its task sees it. A reset or a run that ends
before the scene does logs a start's error that reached no one. A run that ends before a scene that
has taken a step did -- at ``--seconds`` or ``--steps``, on a signal, by the window closing -- says
so as an error, and ``roqsim sim`` exits ``6`` (:ref:`exit-status`); a reset only starts the scene
again. Cancelling a
task, as ``first()`` does to the loser, cancels the machine start it waits on, by its number, or stops the route. A scene yields
nothing and waits on a helper with ``yield from``; a bare ``yield self.run(...)`` is refused. ``navigate(check=False)``,
like ``run(check=False)``, returns the status where another route overtook its own. A program's own
exception stops the run with its own type, the scenario named in a note, and the scene never
reports done. Every scenario takes ``needs:`` (rename a handle) and
``stop_at_end:``; its ``done`` endpoint says when the scene ended.

The same scene in OpenSCENARIO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A scene is written in Python or in OpenSCENARIO (``osc.roqsim``), in the same words and with the same
outcome, so it moves from one to the other line by line:

.. list-table::
   :header-rows: 1

   * - Python scenario
     - OpenSCENARIO
   * - ``yield from self.run(press, "stroke")``
     - ``machine_run(machine: 'press', program: 'stroke')``
   * - ``yield from self.run(worker, "grasp", hand="both", target="tote_1")``
     - ``humanoid_grasp(humanoid: 'worker', hand: 'both', target: 'tote_1')``
   * - ``self.start(...)``, ``self.spawn(...)``, ``self.join(...)``
     - ``parallel:``
   * - ``self.first(...)``
     - ``one_of:``
   * - ``self.wait(1.0)``
     - ``wait elapsed(1s)``
   * - ``self.until(cond)``
     - ``wait <condition>``
   * - ``self.navigate(mover, poses)``
     - ``entity_navigate(entity: 'mover', goal_poses: [...])``
   * - ``self.set_entity_state(entity, pose)``
     - ``set_entity_state(entity: 'crate', pose: ...)``
   * - ``self.entered(gate)``, ``self.dwelled(gate)``, ``self.left(gate)``
     - ``zone_entered(zone: 'gate')``, ``zone_dwelled(zone: 'gate')``, ``zone_left(zone: 'gate')``

An abandoned ``machine_run`` or ``entity_navigate`` stops what it started, as a cancelled task does.
``machine_run`` gives each start a token of its own and cancels by it, at once and right behind the
start, so the next ``machine_run`` finds the machine free and a start another client made is left
alone; a cancel that is refused or gets no answer is logged as an error.

A world names an OpenSCENARIO file as it names a Python scenario, and ``roqsim sim`` runs it through
scenario-execution, in its own loop, with its recording, viewer and control socket::

   - scenario: {file: press_cell.osc}    # relative to the world file
     name: scene

``scenario:`` says which one of a file holding several, ``stop_at_end`` (default true) ends the run with
the scenario, and ``output_dir`` is where its ``test.xml`` goes. Both paths are relative to the world
file that declares the entry (for an inherited one, its parent's), and one an override sets, to the
world being run. A scenario
that fails stops the run with a non-zero exit, and one the run ends before is written to ``test.xml``
as failed and makes ``roqsim sim`` exit ``6``, as for a Python scenario. ``done`` and ``scenario_end`` are as for a Python
scenario. One entry serves a world. scenario-execution is needed only to run: rendering, replaying,
checking or exporting the world runs nothing and parses nothing, though ``roqsim check`` needs
``scenario_execution_roqsim`` to know the entry. ``scenario_execution --simulation roqsim.scenario_adapter:MujocoSim`` remains the
way to let scenario-execution own the loop, for a campaign or for scenario parameters.
``scenario_execution_roqsim/tests`` holds one scene written both ways, and a test holds their
timelines equal.

An entity's states: ``part_state``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What a machine does to a part shows on the part: a strip punched, bent or labelled; a machine's own
lamp on. Each such state is a ``look_<name>`` body under the entity's root body, compiled in and
shown or hidden at run time through :mod:`roqsim.presence`, so a recording replays it::

   <body name="strip">
     <geom type="box" size="0.15 0.02 0.001" mass="0.19"/>
     <body name="look_plain">
       <geom type="box" size="0.15 0.02 0.0001" pos="0 0 0.0011" contype="0" conaffinity="0" mass="0"/>
     </body>
     <body name="look_hole">
       <geom type="cylinder" size="0.005 0.0001" pos="0 0 0.0011" contype="0" conaffinity="0" mass="0"/>
     </body>
   </body>

One ``part_state`` entry serves the world. Its handle, ``part_state``, shows and hides a state by
entity and name (``show``, ``hide``, ``set`` for one of an ``exclusive`` group), and each change is a
``shown``/``hidden`` event::

   - part_state:
       shown: {strip_*: [plain]}            # at the start of every run, by name or pattern
       exclusive: {strip_*: [[plain, hole]]}

A state's bodies are **massless**: one with mass is refused, naming the body, because showing a state
must change how the part looks and collides, never what it weighs. A state that moves the centre of
mass -- a strip bent into an L -- names the root body's inertia while it is shown, as a custom
numeric ``look_<name>_inertia`` of ten values (``pos``, ``quat``, ``diaginertia``); two shown states
that both name one are refused before anything changes, by ``show`` and by ``set`` alike. A pattern
that matches no entity with states, an unknown entity or an unknown state is refused by name. Of an
exclusive group at most one state is shown: ``show`` of a member while another is shown is refused
(``set`` swaps them), and so is a ``shown:`` naming two. The plugin decides nothing: when a part
changes is the machine's or the scenario's.

A state is registered as an entity (kind ``look``), so a recording carries and replays its presence,
but it is not *listed*: ``GetEntities``, ``GetSpawnables`` and the per-entity pose endpoints leave it
out, and spawning, deleting or placing it is refused -- only ``part_state`` changes a state. A replay
draws the shown states; it does not restore the inertia one names, which the picture does not need.

Presence composes, so a state's own presence and its owner's are independent: while the owner is
absent a state shows nothing, and a state changed meanwhile is as it was left when the owner returns.

**Limits.** A state body nested in another state body is refused. A shown state's inertia moves the
physics but not the compiled ``invweight0`` values, so a part held by a weld is slightly softer or
stiffer while it is shown. A state belongs to the nearest entity around it: list ``part_state`` after
an entity nested in another whose states it serves.

Presence in a region: ``zone_trigger``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A light barrier at a belt's end, the space before an automatic door, the die of a press: a box in
which a scene needs to know who is there. ``zone_trigger`` reports it and decides nothing -- what a
presence leads to is a scenario's::

   - zone_trigger:
       pose: {position: {x: -0.9, y: 0.6, z: 1.0}}   # the box's centre, world or `body` frame
       size: [0.24, 0.4, 0.16]                        # full extents (m), as a box's
       entities: [package]                            # name patterns that count; default all
       point: com                                     # com (default) | origin
       dwell: 1.0                                     # s inside before `dwelled`; 0 never
     name: belt_end

It emits ``entered``, ``dwelled`` (with ``after``, its seconds inside) and ``left`` (with
``inside_s``) events, keeps a handle under ``zone:<address>`` (``zone:<name>``, or
``zone:<entity>.<name>`` when nested; ``inside()``, ``entered_at()``, ``dwelling()``,
``entered_since()``, ``dwelled_since()``, ``occupied``, ``counts``, ``dwell``) and publishes
``occupied`` (a ``bool``, ``std_msgs/Bool`` on ROS, under ``<zone>/occupied``, in the namespace of
the entity it is nested under) and ``occupancy``, both the zone's own endpoints, so an entity may
carry several zones. With ``body:`` the box rides on that body; nested under an entity, ``body`` is
named after the entity's prefix, the entity it is nested under is never counted, and while that
entity or the ridden body is absent the zone reports no one -- a zone that only rides another
entity's body still counts that entity. ``point: com`` reads the root body's centre of mass, which a
``part_state`` state that names an inertia moves; ``point: origin`` reads its frame, for a mocap
body.

What a hand works: buttons, drawers, totes
------------------------------------------

Three props in ``roqsim_assets`` are moved by whatever pushes or holds them, never by a controller,
so a humanoid's hand (``roqsim_motion``) or a robot's gripper works them by contact:

* ``push_button``: a sprung button on a housing, facing the housing's +x. It reports itself -- pressed
  past ``threshold`` of its ``stroke`` and released back under ``release`` of it (a snap action, so a
  button ringing as a finger lets go is pressed once), the events ``pressed`` and ``released``, the ``pressed``
  endpoint, a handle under ``button:<name>`` -- and decides nothing: a machine starting because it
  was pressed is a scenario's. Its front face carries the site ``<name>/button``.
* ``drawer_cabinet``: drawers on slide joints with friction and an end stop, each an entity
  (``<name>/drawer_<i>``) with a grip site on its handle, ``<name>/drawer_<i>/grip``.
* ``tote``: a free box with a grip site at each end, ``<name>/grip_l`` and ``<name>/grip_r``, and
  with ``contents: true`` the ``look_full``/``look_empty`` bodies a ``part_state`` shows and hides.

A grip site states the frame a hand holds it in (``roqsim_motion.hands``): +x from the palm toward
the object, +z along the fingers. A hold is a weld between the hand and the object, added when the
world is built and switched on with the object where it is in the hand (``roqsim_motion.contact``).

**A pressable's housing must not collide with its button.** A child body of a body welded to the
world is not filtered from that body's geoms, so a button sunk into its housing is held there by
contact. ``push_button`` excludes the pair (``<contact><exclude>``); a button modelled otherwise needs
the same.

Slots: where to stand, where the hand goes
------------------------------------------

A **slot** is what a prop says about working at it: where a worker stands, which way it faces, and
where its hand goes. It is sites, by a naming convention:

* the **hand target**, named for the slot: a grip site ``<x>/<slot>/grip`` (the grip frame above),
  which ``grasp`` takes; a place frame ``<x>/<slot>`` (+z up, its yaw the heading what is set down
  there is set at), which ``place`` sets down on; or a press face ``<x>/<slot>`` (+x out of the
  face), which ``press`` pushes;
* its **stances**, ``<x>/<slot>/stand``, or ``<x>/<slot>/stand_<k>`` for several: +x the way to
  face. What a stance says is where it stands on the floor and its heading; the site itself is at
  the height of its body's origin.

``approach`` and ``carry`` of ``roqsim_motion`` to a target that states stances -- ``<x>/<slot>``
itself, or its ``<x>/<slot>/grip`` -- walk to the nearest of them and face as it says, unless they
are given a ``standoff`` or a ``facing``; without one they stand ``standoff`` (0.6 m left out) in
front of the target. ``arrived`` carries ``stance``: the stance's site, or the stand-off it used.

A prop's own plugin can state its slots; the ``slots`` component states them on any other body -- a
primitive standing in for a rack, a mesh model, a body of a baked scene -- nested under the entry
whose body it is, in that body's frame, its sites named for the entry::

    - box: {prefix: rack_, pose: {position: {x: 2.0, y: 0.0}}, size: [0.6, 1.2, 0.9], motion: static}
      name: rack
      components:
        - slots:
            body: rack_box      # as the model names it
            slots:
              bin_0: {kind: grip, at: [0.1, 0.0, 0.5, 3.14159], stand: [[0.6, 0.0, 3.14159]]}
              tray: {kind: place, at: [0.0, 0.2, 0.46]}

which states ``rack/bin_0/grip``, ``rack/bin_0/stand`` and ``rack/tray``. A slot's name has no
``/`` and does not begin with ``stand`` (nor with ``grip``, but for a grip slot), and a ``kind``
comes with its ``at``.

Writing your own
----------------

Subclass ``roqsim.plugin.Plugin``, implement the hooks you need, add ``validate_config``, and
either register a ``roqsim.plugins`` entry-point or reference the class directly from the world
YAML. Referenced directly, the ref (``my_pkg.mod:MyPlugin`` or ``./plugins/x.py:Foo``) contains a
colon and is the plugins-list entry's *key*, so **quote it** — ``- "my_pkg.mod:MyPlugin": {...}`` —
to keep the colon from splitting the key.

**A world compiled to look at it acts on nothing.** A render, a replay (``Recording.build``,
``roqsim state --sensor``), ``roqsim check``, a settled export, the scene builder and a map compile
the world with ``Engine(preview=True)``, and ``ctx.preview`` is then true. Such a world still steps
and calls every hook, a replay on each restored sample, so a plugin computes its outputs as in a
run: a replay reads them. What it must not do then is act: write a file a run owns, start or command
anything (a machine's program, a controller switch), or stop the run
(``ctx.request_stop``). Ask ``ctx.preview`` in the hook that acts and skip that part only.

**If your config names a file, implement ``sources``.** ``roqsim.config.world_sources`` — what
``roqsim scenes inputs`` and the exporters' ``--manifest`` report, and what a run harness
stages a world by — walks the YAML's ``extends`` chain and the MJCF's assets. It cannot see
into a plugin's config, so a mesh or a CSV named there is invisible to every caller asking
"what does this world need?" unless the plugin says so. Return absolute paths; entries that do
not exist are dropped, and the hook must never raise (callers treat it as best-effort). It is
the same rule as ``transport_only``: a capability is declared by the plugin, never listed in
the core.

**If your plugin renders an image, implement ``scene_cameras``.** It returns a
``roqsim.scene_content.SensorCamera`` per image -- the plugin's address, the MuJoCo camera it renders
through, ``rgb`` or ``depth``, and the published size and focal lengths -- and the scene exporters
place each as a camera on the body that camera is mounted on, so a viewer of the exported scene can
look through the sensor. ``CameraPlugin`` implements it for every camera in ``roqsim_sensors``. As
with ``sources``, the plugin declares it; the exporters never guess a sensor from the model's
``<camera>`` list.

**And resolve it against ``self.dir_for(key)``, not the CWD**, with ``key`` the config key that
names the file (``model``, ``avoidance.steer``). That is the directory of the document the entry was
declared in (``self.base_dir``), or the world being run's where an override set that key, so a path
written beside its document resolves the same wherever the world is opened from. That matters more than it sounds: the working directory is not
the document's directory in general, and need not be the same twice. A world may be opened by
absolute path from somewhere unrelated, or copied under a different root by a tool that stages its
inputs — and a CWD-relative path then names a different file, or none. ``resolve_model`` and
``load_manifest`` both take a ``base_dir`` for this; pass ``self.dir_for(key)``. Code in ``expand``,
which reads a spec rather than a plugin, passes ``roqsim.config.entry_dir(spec, base_dir, key)``. A
bundled model *name* is a provider lookup and is unaffected.

A *spawn* plugin can bundle a model's default plugins by implementing ``expand`` via
``roqsim.manifest.expand_manifest`` (see the manifest mechanism in the :doc:`developer_guide` /
architecture reference). See the porting playbook in the :doc:`developer_guide`.
