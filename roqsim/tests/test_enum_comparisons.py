"""No whole model array is compared with a MuJoCo enum object.

``model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE`` reads right and costs about a microsecond per
geom: numpy compares the enum object with each element in Python. Over a world of thousands of
geoms, on every cast or query, that is more than the work it guards. Compare with ``int(...)`` of
the enum, or index the elements wanted first.
"""

from __future__ import annotations

import re
from pathlib import Path

#: The repository's root: the directory above ``roqsim/tests``.
ROOT = Path(__file__).resolve().parents[2]

#: ``<name>.<model array> ==/!= mujoco.mjt<Enum>.<value>``, the array not indexed first.
WHOLE_ARRAY = re.compile(
    r"\b\w+\.(geom|body|jnt|light|cam|site|actuator|sensor|tendon|eq)_\w+\s*[!=]=\s*mujoco\.mjt\w+\."
)


def test_no_model_array_is_compared_with_an_enum_object():
    found = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
        for path in sorted(ROOT.glob("*/src/**/*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if WHOLE_ARRAY.search(line)
    ]
    assert not found, "compare with int(mujoco.mjt...) instead:\n" + "\n".join(found)
