# Third Party
import numpy as np
import pytest
import torch as t

# Internal
from ftidir import inference

FORWARD_MATRIX = t.tensor([[1.05, 0.1, 0.0], [-0.05, 0.95, 0.08], [0.02, 0.0, 1.1]])
FORWARD_OFFSET = t.tensor([0.05, -0.02, 0.03])


class AffineDisplacement(t.nn.Module):
    """Displacement network for the affine map x -> A x + b."""

    def __init__(self, matrix, offset):
        super().__init__()
        self.linear = t.nn.Linear(3, 3)
        with t.no_grad():
            self.linear.weight.copy_(matrix - t.eye(3))
            self.linear.bias.copy_(offset)

    def forward(self, x):
        return self.linear(x)


def inverse_affine(matrix, offset):
    inverse = t.linalg.inv(matrix)
    return inverse, -inverse @ offset


@pytest.fixture
def coords():
    return t.rand(50, 3, generator=t.Generator().manual_seed(0)) * 1.6 - 0.8


@pytest.fixture
def forward():
    return AffineDisplacement(FORWARD_MATRIX, FORWARD_OFFSET)


@pytest.mark.parametrize("inf_order", [1, 2])
def test_exact_inverse_pair_has_zero_uncertainty(coords, forward, inf_order):
    backward = AffineDisplacement(*inverse_affine(FORWARD_MATRIX, FORWARD_OFFSET))

    mapped, offset = inference.cycle_estimate(forward, backward, coords, inf_order)

    t.testing.assert_close(mapped, coords @ FORWARD_MATRIX.T + FORWARD_OFFSET)
    t.testing.assert_close(offset, t.zeros_like(offset), atol=1e-5, rtol=0)


@pytest.mark.parametrize("inf_order", [1, 2])
def test_taylor_inverse_is_exact_for_affine_backward(coords, forward, inf_order):
    backward_matrix = t.linalg.inv(FORWARD_MATRIX) + 0.03 * t.ones(3, 3)
    backward_offset = t.tensor([0.01, 0.0, -0.02])
    backward = AffineDisplacement(backward_matrix, backward_offset)

    mapped, offset = inference.cycle_estimate(forward, backward, coords, inf_order)

    inv_matrix, inv_offset = inverse_affine(backward_matrix, backward_offset)
    expected_inverse = coords @ inv_matrix.T + inv_offset
    t.testing.assert_close(mapped + offset, expected_inverse, atol=1e-5, rtol=0)


def test_splitting_matches_single_batch(coords, forward):
    backward = AffineDisplacement(FORWARD_MATRIX.T, -FORWARD_OFFSET)

    single = inference.cycle_estimate(forward, backward, coords, max_batch=1000)
    split = inference.cycle_estimate(forward, backward, coords, max_batch=7)

    for a, b in zip(single, split, strict=True):
        t.testing.assert_close(a, b)


def test_splitting_respects_max_batch_at_every_depth(coords, forward, monkeypatch):
    backward = AffineDisplacement(FORWARD_MATRIX.T, -FORWARD_OFFSET)
    batch_sizes = []
    estimate = inference._cycle_estimate

    def spy(forward, backward, points, order):
        batch_sizes.append(points.shape[0])
        return estimate(forward, backward, points, order)

    monkeypatch.setattr(inference, "_cycle_estimate", spy)
    inference.cycle_estimate(forward, backward, coords, max_batch=7)

    assert sum(batch_sizes) == len(coords)
    assert max(batch_sizes) <= 7


def test_compute_landmarks_round_trips_through_zero_displacement():
    zero = AffineDisplacement(t.eye(3), t.zeros(3))
    landmarks = t.tensor([[0.0, 0.0, 0.0], [39.0, 49.0, 59.0]]).numpy()

    moved = inference.compute_landmarks(zero, landmarks, (40, 50, 60))

    t.testing.assert_close(t.tensor(moved), t.tensor(landmarks))


def test_split_batches_keep_no_graphs(coords, forward):
    backward = AffineDisplacement(*inverse_affine(FORWARD_MATRIX, FORWARD_OFFSET))
    outputs = inference.cycle_estimate(
        forward, backward, coords.requires_grad_(True), max_batch=8
    )
    assert not any(output.requires_grad for output in outputs)


def slice_inputs(mask):
    """Networks by direction, and images and mask volumes by role, of a pair
    on a 16 x 16 x 16 grid."""
    networks = {
        "target_to_source": AffineDisplacement(FORWARD_MATRIX, FORWARD_OFFSET),
        "source_to_target": AffineDisplacement(
            *inverse_affine(FORWARD_MATRIX, FORWARD_OFFSET)
        ),
    }
    images = {role: t.rand(16, 16, 16) + 1 for role in ["source", "target"]}
    volume = t.as_tensor(mask, dtype=t.float32)[None, None]
    return networks, images, {"source": volume, "target": volume}


@pytest.mark.parametrize("order", [0, 1, 2])
def test_slice_fields_shapes(order):
    networks, images, masks = slice_inputs(np.ones((16, 16, 16)))

    fields, uncertainties, warped = inference.slice_fields(
        networks, images, masks, [16, 16], loc=0.0, order=order
    )

    for direction in inference.DIRECTIONS:
        assert fields[direction].shape == uncertainties[direction].shape == (16, 16, 3)
        assert warped[direction].shape == (16, 16)
    assert (uncertainties["target_to_source"] != 0).any() == (order > 0)


@pytest.mark.parametrize("mask_outputs", [True, False])
def test_mask_outputs_controls_field_outside_mask(mask_outputs):
    mask = np.zeros((16, 16, 16))
    mask[:, 4:12, 4:12] = 1
    networks, images, masks = slice_inputs(mask)

    fields, _, warped = inference.slice_fields(
        networks, images, masks, [16, 16], loc=0.0, mask_outputs=mask_outputs
    )

    outside = mask[0] == 0
    for field in fields.values():
        moved = np.linalg.norm(field, axis=-1) > 0
        assert moved[~outside].all()
        assert moved[outside].all() == (not mask_outputs)
    assert (warped["target_to_source"][:2] == 0).all() == mask_outputs


def test_cycle_displacement_matches_cycle_estimate(coords, forward):
    backward = AffineDisplacement(*inverse_affine(FORWARD_MATRIX, FORWARD_OFFSET))

    displacement, offset = inference.cycle_displacement(forward, backward, coords, 2)

    mapped, expected_offset = inference.cycle_estimate(forward, backward, coords, 2)
    t.testing.assert_close(displacement, mapped + 0.5 * expected_offset - coords)
    t.testing.assert_close(offset, expected_offset)
    assert not displacement.requires_grad
