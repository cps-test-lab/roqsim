"""No model or data array, read whole from its attribute, is compared with a MuJoCo enum object.

``model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE`` reads right and costs about a microsecond per
element: numpy compares the enum object with each element in Python. Over a world of thousands of
geoms, or an image of object types, on every cast, query or frame, that is more than the work it
guards. Compare with ``int(...)`` of the enum, or index the elements wanted first.

A text search sees the attribute only: an array held in a local name first (``gtype ==``) is the
writer's to wrap, as every such comparison in the tree is.
"""

from __future__ import annotations

import re
from pathlib import Path

#: The repository's root: the directory above ``roqsim/tests``.
ROOT = Path(__file__).resolve().parents[2]

#: ``<name>.<model or data array> ==/!= mujoco.mjt<Enum>.<value>``, either way round, the array
#: not indexed first; a slice (``[:n]``) is an array still.
_ARRAY = r"\b\w+\.(geom|body|jnt|light|cam|site|actuator|sensor|tendon|eq|efc|contact)_\w+(\[\s*:[^\]]*\])?"
_ENUM = r"mujoco\.mjt\w+\.\w+"
WHOLE_ARRAY = re.compile(rf"{_ARRAY}\s*[!=]=\s*{_ENUM}|{_ENUM}\s*[!=]=\s*{_ARRAY}(?!\w|\s*\[)")


def test_no_model_array_is_compared_with_an_enum_object():
    found = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
        for path in sorted(ROOT.glob("*/src/**/*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if WHOLE_ARRAY.search(line)
    ]
    assert not found, "compare with int(mujoco.mjt...) instead:\n" + "\n".join(found)
