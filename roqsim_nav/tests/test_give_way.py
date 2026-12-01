"""The default avoidance model: two movers meeting head-on get past each other.

This is the case the package exists to handle and the one that has no answer without a model at all:
two movers that only *stop* for each other stop nose to nose and stay there. So the assertions are
about the encounter resolving, not about any particular path through it.

Run against the model directly where the property is geometric, and through a world where it is
about the integration.
"""

from __future__ import annotations

import numpy as np
import pytest

from roqsim_nav.avoidance.give_way import GiveWayModel


def _model(**params) -> GiveWayModel:
    model = GiveWayModel()
    model.configure(None, params)
    return model


def _pair(model, gap=4.0, speed=1.0):
    """Two agents ``gap`` apart on the x axis, each heading at the other."""
    a = model.add_agent("a", radius=0.3, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.3, max_speed=2.0, yields=True, params={})
    model.submit(a, (-gap / 2, 0.0), (speed, 0.0), (speed, 0.0))
    model.submit(b, (gap / 2, 0.0), (-speed, 0.0), (-speed, 0.0))
    model.solve(0.02)
    return a, b


def test_a_head_on_pair_is_pushed_to_opposite_sides():
    """The whole point: a symmetric encounter must have an asymmetric outcome.

    'Steer away from them' is symmetric and leaves the pair mirroring each other into the collision.
    'Steer to your own right' is not, so the two lateral pushes point opposite ways in the world.
    """
    model = _model()
    a, b = _pair(model)
    lat_a, lat_b = float(model.result(a)[1]), float(model.result(b)[1])
    assert lat_a != pytest.approx(0.0, abs=1e-6), "the encounter produced no course change at all"
    assert lat_a * lat_b < 0.0, "both were pushed the same way in the world -- they still collide"


def test_the_side_rule_is_configurable_and_mirrors():
    right = _model(side="right")
    a, _ = _pair(right)
    left = _model(side="left")
    c, _ = _pair(left)
    assert float(right.result(a)[1]) == pytest.approx(-float(left.result(c)[1]))


def test_an_unknown_side_is_refused():
    with pytest.raises(ValueError, match="'right' or 'left'"):
        _model(side="middle")


def test_speed_is_preserved_by_the_course_change():
    """It changes where a mover is going, not how fast: the follower assumes a constant speed, and
    a push that added to it would read as accelerating out of a conflict."""
    model = _model()
    a, _ = _pair(model, speed=0.8)
    assert float(np.linalg.norm(model.result(a))) == pytest.approx(0.8, abs=1e-9)


def test_agents_that_are_separating_are_left_alone():
    model = _model()
    a = model.add_agent("a", radius=0.3, max_speed=2.0, yields=True, params={})
    model.add_agent("b", radius=0.3, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.0, 0.0), (-1.0, 0.0), (-1.0, 0.0))  # driving away
    model.submit(1, (1.0, 0.0), (1.0, 0.0), (1.0, 0.0))
    model.solve(0.02)
    assert model.result(a) == pytest.approx([-1.0, 0.0])


def test_a_non_yielding_agent_is_never_moved():
    """`yields=False` is the subject of the experiment: this model may not touch it."""
    model = _model()
    a = model.add_agent("a", radius=0.3, max_speed=2.0, yields=False, params={})
    model.add_agent("b", radius=0.3, max_speed=2.0, yields=True, params={})
    model.submit(a, (-1.0, 0.0), (1.0, 0.0), (1.0, 0.0))
    model.submit(1, (1.0, 0.0), (-1.0, 0.0), (-1.0, 0.0))
    model.solve(0.02)
    assert model.result(a) == pytest.approx([1.0, 0.0])


def test_a_stopped_mover_is_not_steered():
    """Stopping is the caution probe's decision; overriding it here would undo it."""
    model = _model()
    a = model.add_agent("a", radius=0.3, max_speed=2.0, yields=True, params={})
    model.add_agent("b", radius=0.3, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
    model.submit(1, (1.0, 0.0), (-1.0, 0.0), (-1.0, 0.0))
    model.solve(0.02)
    assert model.result(a) == pytest.approx([0.0, 0.0])


def test_it_is_deterministic():
    """An opponent whose avoidance varied run to run would not be apparatus."""
    first = _model()
    a, _ = _pair(first)
    second = _model()
    c, _ = _pair(second)
    assert np.array_equal(first.result(a), second.result(c))


def test_a_head_on_pair_already_apart_keeps_the_side_each_is_on():
    """Coming the other way 0.3 m to its right, each has the other on its right: each gives way to
    its left, so the pair parts. Giving way to its own right, by the rule, each would steer across
    the other's way and into it."""
    model = _model()
    a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
    model.submit(a, (-0.6, 0.15), (0.5, 0.0), (0.5, 0.0))
    model.submit(b, (0.6, -0.15), (-0.5, 0.0), (-0.5, 0.0))
    model.solve(0.02)
    lat_a, lat_b = float(model.result(a)[1]), float(model.result(b)[1])
    assert lat_a > 0.0, "it gave way to its right, toward the other's side"
    assert lat_b < 0.0, "it gave way to its right, toward the other's side"


def test_two_standing_face_to_face_round_a_corner_give_way_to_opposite_sides():
    """Held where they met at a corner, each facing where it wants to go, into the other, their
    facings 11 degrees off opposite: they give way to opposite sides in the world. Judged against
    each one's own heading, one would read the other on its line and the other beside it, and both
    would give way the same way."""
    model = _model()
    a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.59, -2.92), (0.0, 0.0), (0.49, -0.10))
    model.submit(b, (1.19, -3.09), (0.0, 0.0), (-0.50, -0.02))
    model.face(a, float(np.arctan2(-0.10, 0.49)))
    model.face(b, float(np.arctan2(-0.02, -0.50)))
    model.solve(0.02)
    side_a = float(model.result(a)[1] - (-0.10))
    side_b = float(model.result(b)[1] - (-0.02))
    assert side_a * side_b < 0.0, "both gave way the same way in the world: they still meet"


def test_two_going_the_same_way_closing_in_from_beside_each_other_part():
    """Going the same way, each turning back toward its own line and so toward the other, they
    face nearly alike: each gives way away from the side the other is on beside its heading, and
    the pair parts. Read from how they differ, the side would be a matter of a few degrees of
    heading, and one would give way toward the other."""
    model = _model()
    a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.0, 0.0), (1.4, -0.10), (1.40, -0.10))
    model.submit(b, (0.4, -0.55), (1.4, 0.20), (1.39, 0.20))
    model.solve(0.02)
    assert float(model.result(a)[1]) > -0.10, "it gave way toward the other, beside it to its right"
    assert float(model.result(b)[1]) < 0.20, "it gave way toward the other, beside it to its left"


def test_a_neighbour_giving_way_sideways_toward_it_is_not_a_crosser():
    """Beside it and going its way, a neighbour is pushed sideways toward it by its own giving
    way, its body still facing their way: it gives way away from it. Judged by that sideways
    motion alone it was a crosser, passed behind on the side it came from, and it gave way into
    it."""
    model = _model()
    a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.0, 0.0), (1.4, 0.0), (1.4, 0.0))
    model.submit(b, (-0.3, -0.62), (0.93, 1.05), (1.4, 0.0))
    model.face(a, 0.0)
    model.face(b, 0.0)
    model.solve(0.02)
    assert float(model.result(a)[1]) > 0.0, "it gave way toward the neighbour beside it"


@pytest.mark.parametrize("plan", [(-0.50, -0.02), (0.0, 0.0), (0.0, 0.5), (0.5, 0.0)])
def test_it_reads_what_can_be_seen_of_the_other_not_its_plan(plan):
    """Which way it gives way follows where the other is, how it moves and where its body faces,
    not what the other's planner wants: whatever the other's preferred velocity, the same."""

    def solve(theirs):
        model = _model()
        a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
        b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
        model.submit(a, (0.59, -2.92), (0.0, 0.0), (0.49, -0.10))
        model.submit(b, (1.19, -3.09), (0.0, 0.0), theirs)
        model.face(a, float(np.arctan2(-0.10, 0.49)))
        model.face(b, float(np.arctan2(-0.02, -0.50)))
        model.solve(0.02)
        return model.result(a)

    assert np.array_equal(solve(plan), solve((-0.50, -0.02)))


def test_a_standing_robot_and_a_standing_walker_alike_get_the_same_side():
    """Standing in the same place, facing the same way, one that gives way and one that does not
    are given way to alike: whether another mover gives way is its controller's setting, which
    nobody walking toward it can see."""

    def solve(yields):
        model = _model()
        a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
        b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=yields, params={})
        model.submit(a, (0.59, -2.92), (0.0, 0.0), (0.49, -0.10))
        model.submit(b, (1.19, -3.09), (0.0, 0.0), (0.0, 0.0))
        model.face(a, float(np.arctan2(-0.10, 0.49)))
        model.face(b, float(np.arctan2(-0.02, -0.50)))
        model.solve(0.02)
        return model.result(a)

    assert np.array_equal(solve(True), solve(False))


@pytest.mark.parametrize("offset", [0.10, -0.15])
def test_a_mover_strafing_reads_itself_as_the_other_sees_it(offset):
    """A drives along x facing across its way (a base holding its heading while it strafes); B
    comes the other way, facing it, ``offset`` to A's left. B reads A by its motion, its facing
    being far off it, and A reads itself the same way: they give way to opposite sides. Read by
    its facing, A saw another geometry than B, and both gave way the same way in the world."""
    model = _model()
    a = model.add_agent("a", radius=0.23, max_speed=2.0, yields=True, params={})
    b = model.add_agent("b", radius=0.23, max_speed=2.0, yields=True, params={})
    model.submit(a, (0.0, 0.0), (0.5, 0.0), (0.5, 0.0))
    model.submit(b, (2.0, offset), (-0.5, 0.0), (-0.5, 0.0))
    model.face(a, float(np.pi / 2))
    model.face(b, float(np.pi))
    model.solve(0.02)
    lat_a, lat_b = float(model.result(a)[1]), float(model.result(b)[1])
    assert lat_a * lat_b < 0.0, f"both gave way the same way in the world ({lat_a}, {lat_b})"
