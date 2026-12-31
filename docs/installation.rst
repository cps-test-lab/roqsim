Installation
============

roqsim consists of multiple packages:

* ``roqsim`` — the ROS-free framework core (engine, plugins API, drivers, the ``roqsim`` command tree).
* ``roqsim_sensors`` — generic sensor plugins and models (lidar, OAK-D RGB-D, RealSense, force/torque,
  fiducial markers).
* ``roqsim_assets`` — the prop library (furniture, containers, fittings) and the scene tools.
* ``roqsim_scenes`` — baked MJCF scenes and the world/floorplan generators.
* ``roqsim_mobile`` — wheeled **bases**: floorplan, ``spawn_robot``, diff-drive, omni-drive,
  Ackermann drive, and the base models (TurtleBot 3/4, Husky, Jackal, Warthog and more; see
  :doc:`models`).
* ``roqsim_manipulation`` — manipulator **plugins** (``spawn_arm``, ``arm_controller``,
  ``cartesian_admittance``); ``roqsim_manipulation_assets`` — the arm and gripper **models**.
* ``roqsim_mobile_manipulation`` — robots that are a base **and** an arm (``frankie``, ``tiago_pro``);
  the one package depending on both families.
* ``roqsim_humanoid`` / ``roqsim_quadruped`` — legged robot families; ``roqsim_aerial`` — aerial
  vehicles and their controllers; ``roqsim_walker`` — kinematic pedestrians (dynamic obstacles, not a
  robot family).
* ``roqsim_spot_sdk`` — Boston Dynamics' Spot SDK services for a simulated Spot, so a
  ``bosdyn-client`` program runs against roqsim (:doc:`spot_sdk`). It installs Boston Dynamics'
  ``bosdyn-api``, which is proprietary under its own licence (``roqsim_spot_sdk/THIRD_PARTY.md``).
* ``roqsim_nav`` — 2D navigation (A\* over the model's walls, a behaviour tree, the ``navigator``
  plugin), shared by robots, props and walkers.
* ``roqsim_ros_messages`` — ROS 2 messages without ROS: the converters the ROS 2 bridge publishes
  with, CDR, and ``roqsim rebuild --format rosbag``, a ROS 2 bag of a run written from its recording. The bridge needs
  it installed beside ``roqsim``.
* ``roqsim_mcp`` — an MCP server over the plugin, model and world catalogs (``roqsim mcp serve``).
* ``roqsim_scene_builder`` — the human-in-the-loop scene windows.
* ``scenario_execution_roqsim`` — the OpenSCENARIO 2 vocabulary (``import osc.roqsim``): what a
  scenario can ask a running simulation and what it can break in one. Named for
  scenario-execution's own convention rather than ours, because that is the project it plugs into.
* ``ros2_ws/`` — colcon packages: ``roqsim_ros_bridge`` (the ROS 2 bridge), ``roqsim_nav2_example``
  (a nav2 example + test), ``roqsim_create3_toolbox`` (the Create 3 / TurtleBot 4 stack, see
  :doc:`create3_stack`), and ``roqsim_nav_ros`` with its ``roqsim_nav_interfaces``.

Install what you need: every package pulls its own dependencies, and ``make venv`` installs them all
in editable mode.

The Makefile (recommended)
--------------------------

.. code-block:: bash

   make venv     # create .venv and install every package + test/docs/format tooling
   make help     # list all targets

The virtual environment is created with ``--system-site-packages`` **on purpose**: when you later
``source`` a ROS 2 distribution, its Python packages (``rclpy``, nav2, ``simulation_interfaces``)
become importable by the *same* interpreter that has MuJoCo and the roqsim packages. This avoids
the common footgun where ``ros2 run`` uses ``/usr/bin/python3``, which cannot see your venv.

Manual install
--------------

.. code-block:: bash

   python3 -m venv --system-site-packages .venv
   .venv/bin/pip install -e "roqsim[test]" -e "roqsim_sensors[test]" -e "roqsim_mobile[test]"

Upgrading an existing venv to MuJoCo 4.0
----------------------------------------

The packages pin ``mujoco>=4.0,<4.1``. From 4.0, MuJoCo's ``mujoco`` distribution is split into
``mujoco-core`` (the C library and bindings) and ``mujoco-studio`` (Studio and the Filament
bindings), and ``mujoco`` installs both. A plain ``pip install`` over an older ``mujoco`` removes
files that now belong to ``mujoco-core``, so uninstall it first:

.. code-block:: bash

   .venv/bin/pip uninstall -y mujoco
   .venv/bin/pip install -e "roqsim[test]"    # or `make venv` again

ROS 2 (optional)
----------------

For the ROS 2 bridge and the nav2 example, source a ROS 2 distribution (Jazzy) and build the
workspace:

.. code-block:: bash

   source /opt/ros/jazzy/setup.bash
   make build-ros          # colcon build ros2_ws (only runs when ROS is sourced)
   source ros2_ws/install/setup.bash

External assets (fetched + converted, not committed)
----------------------------------------------------

Some vendor CAD/mesh sources have unclear redistribution terms, so instead of committing derived files
roqsim **regenerates them locally** from their sources and git-ignores both. They are declared in
``external/external_assets.yaml`` — per resource: sources with URLs, a conversion script and its
dependencies, and the generated target paths — and driven by:

.. code-block:: bash

   make external-list                 # show resources, their sources and generated targets
   make external-resources            # fetch every source + run its conversion into the targets
   make external-resources RESOURCE=livox_mid360_meshes BLENDER=/path/to/blender   # one resource
   make external-sync-gitignore       # rewrite the managed .gitignore block from the manifest
   make add-external-resource ARGS="--name X --source URL::PATH[::manual] --target PATH ..."

Every source the runner fetches itself is pinned by ``sha256`` and verified after download, so a
regenerated asset is the same asset: a URL names a location, and a vendor that replaces the CAD
behind one would otherwise change every mesh derived from it in silence. A ``manual`` source (behind a
portal) is placed by hand and carries no pin until it is.

Four resources are declared, spanning the shapes the schema supports:

``livox_mid360_meshes``
   The Livox Mid-360 STEP assembly (placed under ``external/sources/livox/``) is tessellated with Open
   CASCADE (``cascadio``) and processed in Blender into the housing and dome meshes. Its source is
   ``manual`` — it sits behind Livox's product page — so the runner tells you where to put the file
   rather than downloading it.

``seyond_robin_w1g_meshes``
   The Seyond Robin W1G housing, the same shape: a ``manual`` STEP source converted into a mesh.

``zivid_xl250_meshes``
   The Zivid 3 XL250 housing and FOV frustum, converted from an STL the runner downloads itself.

``spot_locomotion_policy``
   The NVIDIA-licensed Boston Dynamics Spot policy (``spot_policy.pt`` + ``spot_env.yaml``). A
   **download-only, optional** resource: fetched anonymously from NVIDIA's public bucket, and because it
   is only needed to *run* Spot the fetch is fail-soft — a network error warns and skips instead of
   breaking ``make venv``. ``make venv`` fetches it through this system, and
   ``python -m roqsim_quadruped.policy.fetch_policy`` is a thin wrapper around the same runner. The
   policy is TorchScript, which its licence forbids converting, so running it also takes torch below
   2.16, ``roqsim_quadruped``'s ``spot`` extra; ``make venv`` installs the CPU build.

The tool venv (``external/.venv-tools/``), the fetched sources and the generated outputs are all in the
managed ``.gitignore`` block; only the manifest, the runner and the conversion scripts under
``external/convert/`` are tracked.

Interpreter note
----------------

Because the venv uses ``--system-site-packages``, run ROS entry points with the **venv interpreter**
so ``roqsim`` is importable, e.g.:

.. code-block:: bash

   source /opt/ros/jazzy/setup.bash
   source ros2_ws/install/setup.bash
   .venv/bin/python -m roqsim_ros_bridge.run_bridge \
       --world ros2_ws/src/roqsim_ros_bridge/worlds/turtlebot_ros2.yaml

Container images
----------------

Two images are published to the GitHub Container Registry on every push to ``main``, each as a
multi-architecture index covering **linux/amd64 and linux/arm64** — so the same reference works on
an x86 node and on an arm64 machine (an Apple Silicon laptop, a Graviton/Ampere node, an arm64
robot host) with nothing to select by hand:

``ghcr.io/cps-test-lab/roqsim``
   The lean core: ROS-free, headless MuJoCo, with every package except ``roqsim_quadruped``,
   ``roqsim_render_splat``, ``roqsim_scene_builder`` and ``roqsim_spot_sdk``. It carries no torch:
   the humanoids' policies run on onnxruntime, and the quadruped is left out because its Spot policy
   needs torch and may not be redistributed. Build with ``INCLUDE_TORCH_PKGS=1`` to add CPU torch
   and the quadruped.
   ``ENTRYPOINT`` is the ``roqsim`` command tree, so the image is used the
   way the CLI is:

   .. code-block:: bash

      docker run --rm ghcr.io/cps-test-lab/roqsim --help
      docker run --rm -v "$PWD:/work" -w /work ghcr.io/cps-test-lab/roqsim \
          sim my_world.yaml --headless --seconds 10

``ghcr.io/cps-test-lab/roqsim-ros``
   ROS 2 Jazzy, nav2, MoveIt and rviz2, every package except ``roqsim_scene_builder`` and
   ``roqsim_spot_sdk``, and every
   ``ros2_ws`` package colcon-built. Its entrypoint sources ROS and the workspace, then execs what
   you pass:

   .. code-block:: bash

      docker run --rm ghcr.io/cps-test-lab/roqsim-ros ros2 pkg list

Neither image lists its packages. ``container/packages.py`` finds them the way the Makefile does and
names each exclusion with its reason: ``roqsim_scene_builder``'s tools are windows a person answers
in, and the images are headless; ``roqsim_spot_sdk`` would bring Boston Dynamics' proprietary SDK
into an image that is then redistributed. A new package therefore goes into both images with no edit, and
each build fails if what it installed differs from that set.

Neither image sets ``MUJOCO_GL``: which offscreen backend works is a property of the node the image
lands on, not of the image, so both backends are installed and
:func:`roqsim.gl.select_offscreen_gl` picks at import. Baking a value in would override that choice
with a guess — see :doc:`architecture`.

What is published, and for how long
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only two kinds of tag exist: ``latest``, which follows ``main``, and released versions from a ``v*``
git tag (``1.4.2`` and ``1.4``). A pull request builds and smoke-tests every architecture but pushes
nothing, so no branch or PR tag is ever created.

The package listing also holds **untagged** manifests, and that is normal rather than debris: each
architecture is pushed as its own untagged manifest and a tag is the index that references them, so
half of every multi-arch image is untagged by construction. A weekly job
(``cleanup_untagged_images.yml``) removes untagged manifests that no tagged index references and
that are older than a grace window — it walks the tagged manifests first, because deleting an
index's children would break the index. The grace window exists because untagged is not the same as
unused: anything that pinned an image by digest still needs that digest after the tag has moved on.

Layer caching goes to a ``roqsim-buildcache`` package rather than to the GitHub Actions cache, which
is capped per repository and scoped per git ref — multi-GB image layers stored there thrash to a
zero hit rate and starve the other workflows of the same cache. The cache tag is overwritten on each
push, so its orphaned blobs are cleaned up by the same weekly job.

Building them yourself
~~~~~~~~~~~~~~~~~~~~~~

``container/build.sh`` wraps ``docker build`` with the repo root as its context. It builds for the
host by default, which is what a local test wants:

.. code-block:: bash

   ./container/build.sh --image roqsim
   ./container/build.sh --platform linux/arm64 --image roqsim   # one explicit architecture

``--multiarch`` instead builds every architecture the image is published for, reading the list from
``container/platforms.env``. It requires ``--push`` and ``--project``: a multi-platform build
produces an index, and since the local daemon can hold only one image there is nowhere but a
registry for the result to go.

.. code-block:: bash

   ./container/build.sh --multiarch --project ghcr.io/cps-test-lab --push

The architecture policy
~~~~~~~~~~~~~~~~~~~~~~~

``container/platforms.env`` is the single source of truth for which architectures each image is
built for, read by both ``container/build.sh`` and ``.github/workflows/image.yml`` — so a local
build and a CI build cannot disagree about what an image is. It also maps each platform to the
GitHub runner native to it, because CI builds each architecture on its own hardware and merges the
results into one manifest rather than emulating under QEMU.

That is a correctness measure before it is a speed one. Asking buildx for an architecture the base
image does not publish does not fail — it takes the base's only architecture, labels it with the
one requested, and pushes an image that dies with ``Invalid ELF image for this architecture`` the
first time anything execs inside it, at run time and on someone else's machine. A native build has
no second architecture present to mislabel, and CI additionally runs each freshly built image on
its own native hardware before pushing, which is the only check that catches this class of fault:
a mislabelled image builds, pushes and inspects perfectly.

Adding an architecture is therefore one edit in ``container/platforms.env`` (its platform line plus
a ``RUNNER_`` mapping) and nothing in the workflow. ``make check`` fails if a platform has no
runner mapped, or if the workflow starts naming an architecture of its own. The ceiling is what the
**base** image publishes: ``python:*-slim`` and the official ``ros:*-ros-base`` are both
multi-architecture indexes, which is what makes arm64 available here at all.
