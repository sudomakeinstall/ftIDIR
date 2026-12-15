# Third Party
import numpy as np
import pytest
import torch as t

# Internal
import tests.helpers as helpers
from ftidir.cli import surface


def image(array, spacing=(1.0, 1.0, 2.0)):
    return helpers.plain_image(array, spacing)


def cube(offset=0):
    array = np.zeros((8, 8, 8), np.uint8)
    array[2 + offset : 6 + offset, 2:6, 2:6] = 1
    return array


def test_pair_surface_metrics_compare_each_direction_with_its_reference():
    source, target = image(cube()), image(cube(offset=1))

    metrics = surface.pair_surface_metrics(
        source, target, image(cube(offset=1)), image(cube()), {1: "LV", 2: "RV"}
    )

    assert metrics["hd95_target_to_source"]["LV"] == pytest.approx(0)
    assert metrics["assd_source_to_target"]["mean"] == pytest.approx(0)
    assert metrics["hd95_target_to_source"]["RV"] is None


def test_pair_surface_metrics_measure_in_mm_along_z():
    source, target = image(cube()), image(cube(offset=1))

    metrics = surface.pair_surface_metrics(source, target, source, target, {1: "LV"})

    assert metrics["hd95_target_to_source"]["LV"] == pytest.approx(2.0)


def test_pair_surface_metrics_reject_mismatched_grids():
    source = image(cube())
    other = image(cube(), spacing=(1.0, 1.0, 1.0))

    with pytest.raises(ValueError):
        surface.pair_surface_metrics(source, source, other, source, {1: "LV"})


def test_tracked_surface_metrics_are_zero_without_motion():
    label_maps = {0: image(cube()), 2: image(cube())}

    def displacement(at, to):
        return lambda coords: t.zeros_like(coords)

    found = surface.tracked_surface_metrics(
        displacement, label_maps, 4, {1: "A"}, "cpu"
    )

    assert set(found) == {"0_2", "2_0"}
    for routes in found.values():
        assert set(routes) == {"direct", "forward", "reverse"}
        assert all(route["hd95"]["A"] == 0 for route in routes.values())
