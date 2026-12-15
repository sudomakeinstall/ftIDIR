# Third Party
import pytest
import torch as t

# Internal
import experiments.common.routes as routes
import tests.helpers as helpers


def test_frames_between_steps_towards_the_end_frame():
    assert routes.frames_between(3, 0, 5, sequential=True) == [3, 2, 1, 0]
    assert routes.frames_between(1, 3, 5, sequential=True) == [1, 2, 3]
    assert routes.frames_between(3, 0, 5, sequential=False) == [3, 0]
    assert routes.frames_between(2, 2, 5, sequential=True) == [2]


def test_follow_composes_each_step():
    coords = t.zeros(4, 3)

    moved = routes.follow(
        helpers.shifts_displacement([0.0, 0.1, 0.3]), [0, 1, 2], coords
    )

    assert moved[:, 0] == pytest.approx(t.full((4,), 0.3))
