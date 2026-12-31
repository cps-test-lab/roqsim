"""A walker whose dwell at its start is several seconds sets off that much later than one with none.

The navigator's `dwell` has one entry per route point with the start's first; that entry is a wait
before the walker sets off. It holds however the walker's route is followed: given exactly, planned,
or with a model steering it.
"""

from __future__ import annotations

import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine

START = (-2.0, 0.0)
GOALS = [[1.0, 0.0], [2.5, 0.0]]
AWAY = 0.05  # m from its start: the walker has set off
TICK = 0.06  # s: its navigator ticks at 20 Hz

ROUTES = {
    "exact, on its route": {
        "route_mode": "exact",
        "avoidance": {"steer": "none", "stop": True, "sidestep": False},
    },
    "planned, on its route": {
        "route_mode": "plan",
        "avoidance": {"steer": "none", "stop": True, "sidestep": False},
    },
    "planned, steered by a model": {
        "route_mode": "plan",
        "avoidance": {"steer": "give_way", "stop": False},
    },
}


def _engine(tmp_path, dwell, route):
    world = {
        "sim": {"pacing": "asap"},
        "components": [
            {
                "walker": {
                    "walker": "MaleVisitorWalk",
                    "skin": False,
                    "pose": {"position": {"x": START[0], "y": START[1]}},
                },
                "name": "pedestrian",
                "components": [
                    {
                        "navigator": {
                            "output": "walker",
                            "speed": 1.0,
                            "goals": GOALS,
                            "dwell": dwell,
                            **route,
                        }
                    }
                ],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=tmp_path))
    engine.ctx.seed = 0
    engine.setup()
    engine.reset()
    return engine


def _set_off(engine, seconds=6.0):
    """Sim time the walker is first ``AWAY`` from its start, and when it passes x = 0."""
    nav = next(p for p in engine.plugins if type(p).__name__ == "NavigatorPlugin")
    start = np.asarray(START, dtype=float)
    left = passed = None
    for _ in range(int(seconds / engine.ctx.dt)):
        engine.step()
        pos = np.asarray(nav._state.pos, dtype=float)
        if left is None and float(np.linalg.norm(pos - start)) > AWAY:
            left = engine.ctx.sim_time
        if passed is None and pos[0] >= 0.0:
            passed = engine.ctx.sim_time
            break
    return left, passed


@pytest.mark.parametrize("route", ROUTES.values(), ids=ROUTES.keys())
def test_a_walker_with_a_dwell_at_its_start_sets_off_that_much_later(tmp_path, route):
    def times(start_dwell):
        engine = _engine(tmp_path, [start_dwell, 0.0, 0.0], route)
        try:
            return _set_off(engine)
        finally:
            engine.shutdown()

    (now, now_x), (late, late_x) = times(0.0), times(3.0)
    assert now is not None and now_x is not None, "the walker with no dwell never set off"
    assert late is not None and late_x is not None, "the walker with a dwell never set off"
    assert now < 0.5, f"with no dwell at its start it sets off at once, not at {now:.2f} s"
    assert late - now == pytest.approx(3.0, abs=TICK), (
        f"a 3 s dwell at its start set it off {late - now:.2f} s later"
    )
    assert late_x - now_x == pytest.approx(3.0, abs=TICK)
