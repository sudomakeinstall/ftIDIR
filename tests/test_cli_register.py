# Third Party
import numpy as np
import pytest

# Internal
import tests.helpers as helpers
from ftidir.cli import register


def test_landmark_errors_are_physical_and_snap_only_the_propagated_points():
    image = helpers.oblique_image(np.zeros((12, 14, 16)))
    truth = np.array([[2.0, 3.0, 4.0]])
    propagated = np.array([[3.4, 3.0, 4.0]])

    errors = register.landmark_errors(propagated, truth, image)
    snapped = register.landmark_errors(propagated, truth, image, snap=True)

    assert errors[0] == pytest.approx(1.4 * 2.5)
    assert snapped[0] == pytest.approx(2.5)
