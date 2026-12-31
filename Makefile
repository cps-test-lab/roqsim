# roqsim developer workflow.
#
# The venv is created with --system-site-packages so a *sourced* ROS 2 (rclpy, nav2,
# simulation_interfaces) is importable by the same interpreter that has mujoco + our editable
# packages. This avoids the "ros2 run uses /usr/bin/python3 which lacks roqsim" footgun.
#
# Typical flow:
#   make venv                         # one-time: create .venv, install packages + tooling
#   source /opt/ros/jazzy/setup.bash  # (only needed for ROS / nav2)
#   make test                         # unit tests always; + nav2 integration when ROS is sourced

VENV       ?= .venv
PY         := $(VENV)/bin/python
PIP        := $(VENV)/bin/pip
# Invoke tools as modules: with a --system-site-packages venv, console scripts (pytest, ruff,
# sphinx-build) may be satisfied from the system and have no wrapper in $(VENV)/bin.
# Third-party pytest plugins are never wanted here, and with a sourced ROS they are actively harmful:
# --system-site-packages makes ROS's launch_testing / launch_testing_ros entry points visible, and they
# declare hooks with signatures modern pytest removed, so collection dies with PluginValidationError
# before a single test runs. Nothing in this tree uses a plugin -- fixtures, monkeypatch, parametrize
# and skipif are all core -- so autoload goes off rather than blocking each offender by name
# (blocking one only exposes the next).
export PYTEST_DISABLE_PLUGIN_AUTOLOAD ?= 1
PYTEST     := $(PY) -m pytest
# Parallelism here is bounded by MEMORY, not by cores, and the margin is thinner than it looks: a
# full serial run peaks at ~3.2 GB RSS, because between them these tests import mujoco, torch, cv2
# and matplotlib and load every robot mesh in the tree. An xdist worker is a fresh interpreter that
# ends up doing all of that too, so budget ~3 GB PER WORKER. That is why the default is a small
# number and not `auto`: on a many-core machine `-n auto` asks for one worker per core, wants tens
# of GB, and is OOM-killed (exit 137) rather than merely slow. Raise JOBS if you have the RAM;
# `make test JOBS=1` is the serial fallback and the first thing to try if a parallel run looks
# flaky. The budget also rests on the root conftest.py, which runs the cycle collector after every
# test: a built world is a reference cycle, and left to the collector's own schedule a worker on
# Python 3.14 holds many gigabytes of finished tests' MuJoCo models and data.
# xdist is named explicitly because PYTEST_DISABLE_PLUGIN_AUTOLOAD above switches autoload off
# wholesale -- without `-p xdist` the plugin is simply absent and `-n` is an unrecognised argument.
# --dist loadfile keeps every test in a file on one worker, which is what lets a module-scoped
# fixture be built once rather than once per worker.
JOBS       ?= 2
XDIST      := $(if $(filter-out 1,$(JOBS)),-p xdist -n $(JOBS) --dist loadfile)
RUFF       := $(PY) -m ruff
SPHINX     := $(PY) -m sphinx
# MUJOCO_GL is deliberately NOT set here. `roqsim.gl.select_offscreen_gl` chooses it per MACHINE at
# import time -- egl where a /dev/dri render node exists, osmesa where it does not -- and an explicit
# value is always honoured, so exporting one here overrode that decision for the whole suite with a
# guess that is simply wrong on a CPU-only host. It also cost two CI fixes: a GPU-less runner needed
# libosmesa6 installed anyway, and test_gl_boot had to stop inheriting the PYOPENGL_PLATFORM that
# `import mujoco` derives from this variable. Set it in your own shell to override; do not put it back.
# Blender binary used by external-resource conversions that need it (e.g. the Livox meshes). Override
# with `make external-resources BLENDER=/path/to/blender` if it is not on PATH.
export BLENDER ?= blender
EXTERNAL   := $(PY) external/external_resources.py

# Every package in this dir (each has a pyproject.toml), discovered so a new sibling package is
# picked up by `make venv`/`make test`/`make lint` with no edit here -- as long as it matches one of
# the two name shapes: `roqsim*` for the substrate's own, `scenario_execution_*` for a scenario-execution
# action library, which follows THAT project's naming convention (its own libs are all
# `scenario_execution_<thing>`) rather than ours. sort puts the core `roqsim` first (shorter name sorts
# first) and dedups.
PKGS       := $(sort $(patsubst %/,%,$(dir \
	$(wildcard roqsim*/pyproject.toml) $(wildcard scenario_execution_*/pyproject.toml))))
SRC        := $(addsuffix /src,$(PKGS)) ros2_ws/src
# Tests that need ROS on the path, so they run only in the sourced branch of `make test`. Every
# colcon package's own test/ dir, discovered the same way PKGS is, so no package's suite sits
# outside `make test` for want of being named here.
ROS_TESTS  := $(wildcard ros2_ws/src/*/test)
# Every world any package ships, for `make smoke`. Globbed rather than asked of the CLI: there is no
# worlds-listing subcommand, and a glob also catches a world a package forgot to register.
#
# Split the same way ROS_TESTS is, and for the same reason: a ros2_ws world declares the `ros2_bridge`
# / `sim_interfaces` transport plugins, which ship in a colcon package and cannot resolve in a
# pip-only environment. Those run with --no-communication when ROS is not sourced -- the world still
# compiles and every mesh and texture still has to resolve, which is what smoke is actually for, it
# just publishes nothing. With ROS sourced they run as authored.
#
# The package worlds always run with --no-communication. They are ROS-free by contract, so for most
# of them the flag drops nothing; it exists for a world whose transport is not ROS but a process
# smoke can never supply -- an autopilot that dials in over a socket (`px4_sitl`). The plugin
# declares itself transport-only, so the flag removes it and the airframe still loads, which is
# the half of that world smoke can check.
#
# A world with a scene must finish it within its run, so smoke still means the scene works; one that
# needs more than SMOKE_STEPS says so in its own file with a `# smoke-steps: <n>` line (tools/smoke.py).
WORLDS     := $(wildcard $(addsuffix /src/*/worlds/*.yaml,$(PKGS)))
ROS_WORLDS := $(wildcard ros2_ws/src/*/worlds/*.yaml)
SMOKE_STEPS ?= 200

# pip extras per package, looked up as EXTRAS_<pkg> with EXTRAS_DEFAULT as the fallback. Deliberately
# a lookup rather than $(if $(filter ...)): make splits a function's arguments on commas before
# expanding them, so an extras list written literally inside $(if ...) is torn into separate
# arguments, and `make venv` fails with `-e "rstmarkers,coverage],[test]"`.
# Giving another package extras is one line here and no change below.
#
# These keys MUST match the directory names in $(PKGS). A key that matches nothing falls back
# silently: roqsim_sensors on [test] leaves matplotlib out of the venv, so the NumPy-1-built SYSTEM
# matplotlib leaks in through --system-site-packages instead, failing the coverage and
# passability tests with
# "numpy.core.multiarray failed to import". Same failure mode the scipy pin in roqsim_walker
# documents. If a package's tests import matplotlib, its extras belong here.
EXTRAS_DEFAULT        := [test]
EXTRAS_roqsim_sensors := [test,markers,coverage]
EXTRAS_roqsim_scenes  := [test,preview]
# `roqsim assets collision` measures a prop against its own mesh; its tests exercise the measurement,
# so the dev venv carries the extra even though placing a prop never needs it.
EXTRAS_roqsim_assets  := [test,collision]
# torch for the fetched Spot policy, the one policy that is not ONNX (roqsim_quadruped/THIRD_PARTY.md).
EXTRAS_roqsim_quadruped := [test,spot]
# The GPU ray-cast backend's parity tests need MuJoCo Warp and Warp; with them in the venv they run
# wherever a CUDA device and a driver for PyPI's Warp build are, and skip with the reason elsewhere.
EXTRAS_roqsim_raycast_mjwarp := [test,mjwarp]

.DEFAULT_GOAL := help

.PHONY: help
help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

.PHONY: venv
venv:  ## Create .venv (--system-site-packages) and install packages + dev tooling
	# A Python without ensurepip (Debian's, without python3-venv) cannot create a venv with pip in
	# it; with --system-site-packages the venv still sees the system's pip, which then installs the
	# venv's own.
	python3 -m venv --system-site-packages $(VENV) || { \
		echo "venv: no ensurepip here; creating $(VENV) without pip and installing pip with the system's"; \
		python3 -m venv --system-site-packages --without-pip --clear $(VENV) && \
		$(PY) -m pip install --upgrade pip; }
	$(PIP) install --upgrade pip
	# PyTorch from the CPU wheel index, for one thing only: roqsim_quadruped's `spot` extra (below),
	# which loads the Spot policy this target fetches at its end. That policy is TorchScript and its
	# licence forbids converting it; every other policy runs on onnxruntime. The default PyPI wheel
	# drags in multi-GB CUDA libraries this MuJoCo/EGL sim never uses, so the CPU build goes in first
	# and satisfies the extra. Below 2.16, which has no torch.jit.load (the extra's own bound).
	$(PIP) install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
	# roqsim_sensors also gets its markers (fiducials) + coverage (matplotlib heatmap) extras; see
	# EXTRAS_<pkg> above for why this is a lookup and not an inline conditional.
	$(PIP) install $(foreach p,$(PKGS),-e "$(p)$(or $(EXTRAS_$(p)),$(EXTRAS_DEFAULT))")
	# --ignore-installed for pytest, not tidiness: with --system-site-packages pip counts the SYSTEM
	# pytest as satisfying `pytest>=7.0` from every package's [test] extra, so the runner is never
	# installed here and whatever the host or base image ships is what runs. That is invisible until
	# the host changes -- inside ros:jazzy its pytest collected 1 test instead of 1449 and `make test`
	# exited 5 ("no tests collected") while the same commit passed everywhere else. The venv owns its
	# own test runner.
	# pytest-xdist rides the same --ignore-installed for the same reason, and it is what makes
	# `make test` parallel; the Makefile loads it explicitly (see JOBS above) because plugin
	# autoload is off.
	$(PIP) install --ignore-installed pytest pytest-xdist
	# ruff is PINNED because it is the formatter: `ruff format` output changes between releases,
	# so an unpinned one turns `make lint` red on a commit that touched nothing. It also
	# breaks what the CI workflow promises, that a contributor reproduces CI with one make target:
	# a contributor whose ruff differs from CI's cannot. Bump this deliberately, reformatting in
	# the same commit. sphinx/furo only render docs, so they stay floating.
	$(PIP) install sphinx furo ruff==0.16.4
	$(EXTERNAL) convert --resource spot_locomotion_policy  # fetch the NVIDIA Spot policy (external asset; fail-soft)
	@echo
	@echo "venv ready. For ROS/nav2: 'source /opt/ros/jazzy/setup.bash' then 'make test'."
	@echo "nav2: 'ros2 launch roqsim_nav2_example nav2_turtlebot_depot.launch.py' (see docs/nav2_example.rst)."

.PHONY: build-ros
build-ros:  ## colcon build ros2_ws (only if ROS is sourced)
	@if [ -n "$$ROS_DISTRO" ]; then \
		echo "colcon build (ROS_DISTRO=$$ROS_DISTRO) ..."; \
		cd ros2_ws && colcon build; \
	else \
		echo "ROS not sourced; skipping colcon build."; \
	fi

# The interpreter `make test` runs, made by `make venv` where it does not exist yet -- a fresh
# checkout tests with one command. A PY given on the command line that does not exist fails.
.PHONY: venv-ready
venv-ready:
	@if [ ! -x "$(PY)" ] && ! command -v "$(PY)" >/dev/null 2>&1; then \
		if [ "$(PY)" = "$(VENV)/bin/python" ]; then $(MAKE) venv; \
		else echo "make test: PY=$(PY) does not exist"; exit 1; fi; \
	fi

.PHONY: test test-ros
# A package not installed with everything it declares is left out by name, never silently: its tests
# cannot pass for a reason that is the installation's, and run anyway they stop the whole suite at
# collection (conftest.py). tools/test_packages.py names each one and what it lacks, before the run
# and again after it. Without pytest-xdist the run is serial, and says so.
# SHARD=I/N runs the I-th of N parts of the package tests, split by file (conftest.py), and leaves
# out the ros2_ws tests: CI runs the parts side by side, and `make test-ros` beside them.
SHARD ?=
test: venv-ready  ## Run unit tests; also the ros2_ws tests (incl. nav2 integration) when ROS is sourced
	@pkgs="$$($(PY) tools/test_packages.py $(PKGS))" || exit 1; \
	xdist="$(XDIST)"; \
	if [ -n "$$xdist" ] && ! $(PY) -c "import xdist" 2>/dev/null; then \
		echo "make test: pytest-xdist is not installed -> running serially"; xdist=""; \
	fi; \
	$(PYTEST) $$pkgs tools/tests -q -rs $$xdist --ignore=$(FRANKA_TESTS) \
		$(if $(SHARD),--shard $(SHARD)); status=$$?; \
	$(PY) tools/test_packages.py $(PKGS) >/dev/null; \
	exit $$status
	@if [ -n "$(SHARD)" ]; then \
		echo "SHARD=$(SHARD) -> the ros2_ws tests are left to make test-ros."; \
	elif [ -n "$$ROS_DISTRO" ]; then \
		$(MAKE) test-ros; \
	else \
		echo "ROS not sourced -> skipped the ros2_ws tests (source ROS to include them)."; \
	fi

test-ros: venv-ready  ## Build ros2_ws and run its tests (incl. nav2 integration); fails without ROS sourced
	@if [ -z "$$ROS_DISTRO" ]; then \
		echo "make test-ros: ROS is not sourced (source /opt/ros/<distro>/setup.bash)"; exit 1; \
	fi
	@echo "ROS sourced -> building ros2_ws and running its tests"
	@$(MAKE) build-ros
	@. ros2_ws/install/setup.sh && $(PYTEST) $(ROS_TESTS) -q

# The libfranka in-sync test builds Franka's own client library at its pinned release and runs it
# against the simulated FR3's FCI (roqsim_manipulation/tests/franka_build.py). That needs a C++
# toolchain, CMake, Eigen3, Poco and fmt, so it is not part of `make test`: this target runs it, and
# fails rather than skips when libfranka cannot be built.
FRANKA_TESTS := roqsim_manipulation/tests/test_franka_libfranka.py

.PHONY: test-franka
test-franka: venv-ready  ## libfranka 0.21.3, built from source, against the simulated FCI (needs C++, Eigen3, Poco, fmt)
	$(PYTEST) $(FRANKA_TESTS) -q -rs --confcutdir=$(CURDIR)

# The Khronos glTF Validator is a Node.js program, so it is not part of `make test`: there, the export
# gltf test of a small world runs only when the validator is installed, and says so when it is not.
# This target installs the pinned validator and holds an export of every bundled world and of a bare
# MJCF to it, failing when Node.js is missing rather than skipping.
GLTF_VALIDATOR := tools/gltf_validator

.PHONY: test-gltf
test-gltf:  ## Khronos glTF Validator over an `export gltf` of every bundled world (needs Node.js)
	@command -v node >/dev/null && command -v npm >/dev/null || \
		{ echo "make test-gltf needs Node.js (node and npm on PATH)"; exit 1; }
	cd $(GLTF_VALIDATOR) && npm ci --silent --no-audit --no-fund
	ROQSIM_GLTF_VALIDATOR=required $(PYTEST) -q -k khronos \
		roqsim/tests/test_export_gltf.py roqsim_scenes/tests/test_worlds_export_gltf.py

# The tests gated on scenario-execution, run where it is installed: every action and the in-process
# runner (scenario_execution_roqsim/tests), the reset test's `scenario` case, and the handling scenes'
# OpenSCENARIO twins compared with their Python forms. `make test` runs them
# too, and skips them where scenario-execution is absent -- which is every venv `make venv` makes, since
# it is the `[osc]` extra. This target is for a venv that has it (`$(PIP) install -e
# "scenario_execution_roqsim[osc]"`), and fails rather than skips: first it imports every
# scenario-execution module the tests import, so a broken install is an ImportError here and not a
# quiet importorskip; then it fails if any skip still names scenario-execution.
OSC_TESTS  := scenario_execution_roqsim/tests roqsim/tests/test_reset_restores_configured_state.py \
	roqsim_walker/tests/test_scenes.py
OSC_IMPORTS := scenario_execution.actions.base_action scenario_execution.get_osc_library \
	scenario_execution.model.model_to_py_tree scenario_execution.model.osc2_parser \
	scenario_execution.model.types scenario_execution.scenario_execution_base \
	scenario_execution.simulation scenario_execution.utils.logging
OSC_LOG    := build/test-osc.log

.PHONY: test-osc
test-osc:  ## The scenario-execution tests, in a venv with the [osc] extra; nothing may skip for want of it
	$(PY) -c "import importlib, sys; [importlib.import_module(m) for m in sys.argv[1:]]" $(OSC_IMPORTS)
	@mkdir -p $(dir $(OSC_LOG))
	@$(PYTEST) $(OSC_TESTS) -q -rs $(XDIST) > $(OSC_LOG) 2>&1; status=$$?; cat $(OSC_LOG); \
	if [ $$status -ne 0 ]; then exit $$status; fi; \
	if grep -E '^SKIPPED \[[0-9]+\] [^ ]+:[0-9]+: .*scenario.execution' $(OSC_LOG); then \
		echo "test-osc: the tests above skipped for want of scenario-execution"; exit 1; \
	fi

# One package's tests, e.g. `make test-roqsim_sensors`. Not just a convenience: the full set in one
# process is the memory peak described above, so this is how to bisect an OOM -- and how to re-run
# only what you are editing without paying for the rest. --confcutdir loads the root conftest.py for one
# package as for all: a package installed without what it declares fails naming it.
.PHONY: test-%
test-%:
	$(PYTEST) $* -q --confcutdir=$(CURDIR) --ignore=$(FRANKA_TESTS)

.PHONY: smoke
smoke:  ## Headless-run every shipped world; a world with a scene must finish it (tools/smoke.py)
	@if [ -n "$$ROS_DISTRO" ] && [ -f ros2_ws/install/setup.sh ]; then ros="--ros"; else ros=""; fi; \
	$(PY) tools/smoke.py --roqsim $(VENV)/bin/roqsim --steps $(SMOKE_STEPS) $$ros \
		--worlds $(WORLDS) --ros-worlds $(ROS_WORLDS)

.PHONY: check
check:  ## Publication hygiene: no LFS, every asset folder attributed, no absolute paths
	@$(PY) tools/check_repo.py

.PHONY: ci
ci: lint test smoke check doc  ## Everything CI runs, in CI's order

.PHONY: doc
doc:  ## Build the Sphinx HTML docs into build/html
	$(SPHINX) -b html -W docs build/html
	@echo "docs -> build/html/index.html"

.PHONY: thumbnails
thumbnails:  ## Render each model's preview as <model-dir>/<name>.thumb.png (run when models change)
	$(VENV)/bin/roqsim assets render-thumbnails
	@echo "thumbnails written beside each model (commit them; not a dependency of 'make doc')"

.PHONY: view-doc
view-doc: doc  ## Build the docs and open them in the default browser
	@html="file://$(abspath build/html/index.html)"; \
	echo "opening $$html"; \
	if command -v xdg-open >/dev/null 2>&1; then xdg-open "$$html" >/dev/null 2>&1 & \
	elif command -v open >/dev/null 2>&1; then open "$$html"; \
	else echo "open $$html manually (no xdg-open/open found)"; fi

.PHONY: format
format:  ## Format + autofix all Python with ruff
	$(RUFF) format $(SRC)
	$(RUFF) check --fix $(SRC)

.PHONY: lint
lint:  ## Check formatting/lint with ruff (no changes)
	$(RUFF) format --check $(SRC)
	$(RUFF) check $(SRC)

.PHONY: external-list
external-list:  ## List external assets (sources + generated targets) from external_assets.yaml
	$(EXTERNAL) list

.PHONY: external-fetch
external-fetch:  ## Fetch external-asset sources (manual sources must be placed by hand)
	$(EXTERNAL) fetch $(if $(RESOURCE),--resource $(RESOURCE))

.PHONY: external-resources
external-resources:  ## Fetch + convert external assets into their (git-ignored) targets [RESOURCE=name]
	$(EXTERNAL) convert $(if $(RESOURCE),--resource $(RESOURCE))

.PHONY: external-sync-gitignore
external-sync-gitignore:  ## Rewrite the managed .gitignore block from external_assets.yaml
	$(EXTERNAL) sync-gitignore

.PHONY: franka-upstream franka-upstream-check
franka-upstream:  ## Re-fetch the vendored Franka files at the pins in their SOURCES.toml
	$(PY) external/franka_upstream.py

franka-upstream-check:  ## Check the vendored Franka files against their SOURCES.toml, offline
	$(PY) external/franka_upstream.py --check

.PHONY: add-external-resource
add-external-resource:  ## Append a resource to external_assets.yaml + .gitignore (see `$(EXTERNAL) add -h`)
	$(EXTERNAL) add $(ARGS)

.PHONY: clean
clean:  ## Remove venv, docs build, colcon artifacts, and caches
	rm -rf $(VENV) build
	rm -rf ros2_ws/build ros2_ws/install ros2_ws/log
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} + 2>/dev/null || true
