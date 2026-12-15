# Third Party
import numpy as np
import pytest
import torch as t

# Internal
from ftidir import folding

CPU = t.device("cpu")


def mask(shape=(6, 7, 8)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[2:4, 1:6, 3:8] = 1
    return mask


def scaled(factors):
    """Displacement whose transformation scales each axis by factors."""
    factors = t.tensor(factors)
    return lambda x: x * (factors - 1)


def test_bounding_box_is_a_voxel_wider_within_the_image():
    assert folding.bounding_box(mask()) == (slice(1, 5), slice(0, 7), slice(2, 8))


def test_scaling_has_the_product_of_its_factors_at_every_mask_voxel():
    dets = folding.determinants(scaled([2.0, 1.0, 0.5]), mask(), CPU)

    assert dets == pytest.approx(t.ones(50))


def test_shear_keeps_the_volume():
    def shear(x):
        return t.stack([0.5 * x[:, 2], 0 * x[:, 0], 0 * x[:, 0]], 1)

    dets = folding.determinants(shear, mask(), CPU)

    assert dets == pytest.approx(t.ones(50))


def test_reflection_folds_every_voxel():
    dets = folding.determinants(scaled([-1.0, 1.0, 1.0]), mask(), CPU)

    assert folding.stats(dets) == pytest.approx(
        {
            "folded_fraction": 1.0,
            "folded_count": 50,
            "voxels": 50,
            "min_det": -1.0,
            "sd_log_det": 0.0,
        }
    )


def test_evaluate_gives_both_directions_of_each_pair_over_their_own_masks():
    factors = {
        (0, 1): [2.0, 1.0, 1.0],
        (1, 0): [-1.0, 1.0, 1.0],
        (0, 2): [1.0, 1.0, 1.0],
        (2, 0): [3.0, 1.0, 1.0],
    }
    small = np.zeros((6, 7, 8), dtype=np.uint8)
    small[3, 3, 3:5] = 1
    masks = {0: mask(), 1: small, 2: mask()}

    results = folding.evaluate(
        lambda at, to: scaled(factors[at, to]), masks, [(0, 1), (0, 2)], CPU
    )

    assert [(r["at"], r["to"], r["voxels"]) for r in results] == [
        (0, 1, 50),
        (1, 0, 2),
        (0, 2, 50),
        (2, 0, 50),
    ]
    assert [r["min_det"] for r in results] == pytest.approx([2.0, -1.0, 1.0, 3.0])
