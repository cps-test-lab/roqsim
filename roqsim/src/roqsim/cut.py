"""Which geoms lie above a height cut: the one test the ``ceiling`` plugin opens a roof by.

A geom is above the cut iff all eight corners of its compiled bounding box, posed in the world, are
higher than the cut. A geom that reaches down through it -- a wall, a pillar, a lamp's rod -- stays.
:func:`geoms_above` is that test.
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

#: The eight corners of the unit cube, scaled by a geom's half-extents.
_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))


def geoms_above(model: mujoco.MjModel, data: mujoco.MjData, z: float, pose=None) -> list[int]:
    """The ids of the geoms of *model* whose posed bounding box lies wholly above *z*.

    *data* must hold ``geom_xpos``/``geom_xmat`` (``mj_forward`` has run). *pose*, a ``(pos,
    quat)`` pair, places the whole model in the world first: the pose of the frame a child spec is
    attached on.

    The box is ``geom_aabb``, in the geom's frame (MuJoCo recentres a mesh geom on its inertial
    frame and turns it), so each corner is carried to the world by the geom's pose and then by
    *pose*: ``world_z = p_z + R[2, :] . (xpos + xmat @ corner)``.
    """
    rot = None
    if pose is not None:
        pos, quat = pose
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
        offset, row = float(pos[2]), rot.reshape(3, 3)[2]
    out = []
    for g in range(model.ngeom):
        local = model.geom_aabb[g][:3] + _CORNERS * model.geom_aabb[g][3:]
        xmat = data.geom_xmat[g].reshape(3, 3)
        if rot is None:
            world_z = data.geom_xpos[g][2] + local @ xmat[2]
        else:
            world_z = offset + (data.geom_xpos[g] + local @ xmat.T) @ row
        if world_z.min() > z:
            out.append(g)
    return out
