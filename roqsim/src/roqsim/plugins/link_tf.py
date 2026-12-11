# Copyright (C) 2026 Frederik Pasch
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation plugin: an entity's moving links as live transforms, what robot_state_publisher gives.

A robot's fixed frames go out once, as static transforms (``frames:``, a device's mount); its moving
links -- a leg's hip, upper and lower leg, an arm's links -- change every step, and a viewer or a
stack that looks them up needs them on TF. On a real robot either its driver publishes them (Spot's
does) or ``robot_state_publisher`` computes them from ``joint_states`` and the robot's URDF. This
plugin publishes them from the simulator's own poses, so a world needs neither a URDF nor a
``robot_state_publisher``, and the legs a viewer draws are where the simulated ones are.

Config::

    link_tf:
      # The entity read is the one this entry is NESTED UNDER; at the top of a document it is
      # refused (`requires_owner`).
      rate_hz: 50.0          # publish rate
      links: {}              # body name -> the frame name it is published as, for the moving
                             #   links and their parents (the model's names, before any spawn
                             #   prefix); a body not listed keeps its name

A moving link is a body of the entity that carries a joint of its own (hinge, slide or ball; the
root's free joint is the robot's pose, which odometry states); each is published as a
transform from its parent body, so the chain hangs from the entity's root body (``base_link``) or
whatever ``links`` names it. A body below another entity's root -- an arm spawned onto a base -- is
that entity's and is left out. Fixed bodies are not published: a moving link below one hangs from
the nearest published body above it, the transform composed through the fixed ones, so every link
reaches the root.

Endpoint ``links`` (out) reads a :class:`roqsim.types.Transforms`; over ROS it travels on the
bridge's TF topic with the ``tf`` hint: parent and child under the entity's namespace, stamped with
sim time, as a driver's or ``robot_state_publisher``'s transforms are. A world that runs its own
``robot_state_publisher`` over the robot's URDF switches this plugin off (``enabled: false``):
two publishers of one link is a TF conflict, not redundancy.
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from .. import endpoint
from ..context import SimContext
from ..frames import entity_body
from ..plugin import Plugin
from ..types import Transform, Transforms

_log = logging.getLogger(__name__)

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)


class LinkTfPlugin(Plugin):
    parallel_safe = True  # its endpoint only reads xpos/xquat
    requires_owner = True

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.robot = self.entity
        self.rate_hz = float(self.config.get("rate_hz", 50.0))
        self.renames = dict(self.config.get("links") or {})
        self._ctx = None
        self._pairs: list[tuple[int, int]] = []
        self._names: list[tuple[str, str]] = []

    def validate_config(self, config: dict) -> list[str]:
        errors = self.validate_topics(config)
        if float(config.get("rate_hz", 50.0)) <= 0:
            errors.append("'rate_hz' must be > 0")
        links = config.get("links")
        if links is not None and (
            not isinstance(links, dict)
            or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in links.items())
        ):
            errors.append("'links' maps a body name to the frame name it is published as")
        elif links and len(set(links.values())) != len(links):
            errors.append("'links' publishes two bodies under one frame name")
        return errors

    def configure(self, ctx: SimContext) -> None:
        model = ctx.model
        entity = ctx.entities.get(self.robot)
        prefix = entity.meta.get("prefix", "") if entity else ""
        root = entity_body(ctx, self.robot, who="link_tf").index
        others = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, e.body)
            for e in ctx.entities.all()
            if e.body and e.name != self.robot
        }
        own = self._own_bodies(model, root, others)
        jointed = {
            int(model.jnt_bodyid[j]) for j in range(model.njnt) if int(model.jnt_type[j]) != _FREE
        }
        moving = [b for b in own if b != root and b in jointed]
        if not moving:
            raise RuntimeError(
                f"link_tf: {model.body(root).name!r} has no moving link (a body with a joint of "
                "its own) to publish"
            )

        def name(bid: int) -> str:
            return (model.body(bid).name or f"body{bid}").removeprefix(prefix)

        # A link hangs from the nearest body above it that is itself published -- a moving link or
        # the root -- so a fixed body between them (a chassis plate, a rocker mount) is composed
        # through rather than left as a parent frame that nothing publishes.
        moving_set = set(moving)

        def anchor(bid: int) -> int:
            p = int(model.body_parentid[bid])
            while p != root and p not in moving_set:
                p = int(model.body_parentid[p])
            return p

        anchors = {b: anchor(b) for b in moving}
        published = {name(b) for b in moving} | {name(a) for a in anchors.values()}
        unknown = sorted(set(self.renames) - published)
        if unknown:
            raise RuntimeError(
                f"link_tf: links renames {', '.join(map(repr, unknown))}, which is not a moving "
                f"link of {self.robot!r} or its parent; those are {', '.join(sorted(published))}"
            )
        self._pairs = [(anchors[b], b) for b in moving]
        self._names = [
            (self.renames.get(name(p), name(p)), self.renames.get(name(c), name(c)))
            for p, c in self._pairs
        ]
        self._ctx = ctx
        _log.info("link_tf: %d moving links of %r", len(moving), self.robot)

    @staticmethod
    def _own_bodies(model, root: int, others: set[int]) -> list[int]:
        """*root* and every body below it, short of another entity's root and its subtree."""
        out, stack = [], [root]
        children: dict[int, list[int]] = {}
        for b in range(1, model.nbody):
            children.setdefault(int(model.body_parentid[b]), []).append(b)
        while stack:
            b = stack.pop()
            out.append(b)
            stack.extend(c for c in children.get(b, []) if c not in others)
        return sorted(out)

    @endpoint.out(rate="rate_hz", ros2={"tf": True})
    def links(self) -> Transforms:
        """Each moving link's pose in its parent link, live."""
        d = self._ctx.data
        out = []
        for (parent, child), (pname, cname) in zip(self._pairs, self._names, strict=True):
            prot = d.xmat[parent].reshape(3, 3)
            quat = np.zeros(4)
            pinv = np.zeros(4)
            mujoco.mju_negQuat(pinv, d.xquat[parent])
            mujoco.mju_mulQuat(quat, pinv, d.xquat[child])
            out.append(Transform(pname, cname, prot.T @ (d.xpos[child] - d.xpos[parent]), quat))
        return Transforms(out)
