"""Every output of every world this repository ships describes one instant per step.

Every output of a step describes the instant of its poses: the state the step started from, or
its end under rk4 (architecture §2, "One instant per step"). For each world ``make smoke`` runs (``<package>/src/*/worlds/*.yaml``),
:func:`roqsim.instants.end_reads` must find no output that reads the step's end and no
``post_step`` that writes the state -- a new plugin that does fails here, whatever it is called --
and :func:`roqsim.instants.start_reads` must find the instant ``data/instants.tsv`` pins for each
output, so an output that stops following that instant (a pose sensed a step early, a value
computed in ``pre_step``) fails too.

A world whose package is installed without its declared requirements is left out, as ``make test``
leaves the package out, and so is a world that cannot load here -- a plugin of a package not
installed, an optional extra it needs -- or whose renderer cannot draw here (a GPU it needs),
naming why: whether a world loads and renders is ``make smoke``'s to say. A world with no pins
yet is judged on its end reads and then skipped, naming the lines to add.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from installed_requirements import ROOT, not_testable

from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.instants import end_reads, start_reads
from roqsim.render_api import RenderError

PINNED = Path(__file__).parent / "data" / "instants.tsv"
#: Steps each end-read pass takes: half a second at the usual 2 ms, long enough for a threshold an
#: output compares against, or an integral, to show the perturbation.
STEPS = 250
WORLDS = sorted(
    str(path.relative_to(ROOT))
    for path in ROOT.glob("*/src/*/worlds/*.yaml")
    if (ROOT / path.relative_to(ROOT).parts[0] / "pyproject.toml").is_file()
)


def _pinned() -> dict[str, dict[str, str]]:
    pins: dict[str, dict[str, str]] = {}
    for line in PINNED.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            world, path, instant = line.split("\t")
            pins.setdefault(world, {})[path] = instant
    return pins


@pytest.mark.parametrize("world", WORLDS)
def test_every_output_describes_the_instant_of_the_poses(world):
    if why := not_testable(Path(world).parts[0]):
        pytest.skip(f"{world}: {why}")
    pins = _pinned().get(world)
    try:
        engine = Engine(load_config(str(ROOT / world)), preview=True)
        engine.setup()
    except Exception as exc:  # noqa: BLE001 - make smoke judges loading; this test, the instants
        pytest.skip(f"{world} does not load here: {type(exc).__name__}: {exc}")
    try:
        engine.reset()
        found = end_reads(engine, steps=STEPS)
        assert found.ok, "\n".join(found.messages())
        assert not found.unreplayable, f"not replayable after a reset: {found.unreplayable}"
        instants = start_reads(engine)
    except RenderError as exc:  # its renderer needs what this machine lacks, such as a CUDA GPU
        pytest.skip(f"{world} does not render here: {exc}")
    finally:
        engine.shutdown()
    lines = "\n".join(f"{world}\t{path}\t{instant}" for path, instant in sorted(instants.items()))
    if pins is None and instants:
        pytest.skip(f"{world} has no pins in {PINNED.name}; after reading them, add:\n{lines}")
    assert instants == (pins or {}), f"{world}'s outputs changed their instant; now:\n{lines}"
