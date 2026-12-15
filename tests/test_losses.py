# Third Party
import pytest
import torch as t

# Internal
from ftidir.losses import ncc, regularizers


def affine_displacement(coords, matrix):
    """Displacement u(x) = (A - I) x, so the full map is x -> A x."""
    keep_second_order_graph = 0 * coords**3
    return coords @ (matrix - t.eye(3)).T + keep_second_order_graph


@pytest.fixture
def coords():
    return (
        t.rand(64, 3, generator=t.Generator().manual_seed(0)) * 2 - 1
    ).requires_grad_(True)


def test_ncc_of_identical_signals_is_minimal():
    n = 1000
    x = t.rand(n)

    # Biased covariance over unbiased std bounds NCC at (n-1)/n rather than 1.
    t.testing.assert_close(ncc.loss(x, x), t.tensor(-(n - 1) / n))


def test_ncc_is_invariant_to_affine_intensity_changes():
    gen = t.Generator().manual_seed(0)
    x = t.rand(1000, generator=gen)
    y = t.rand(1000, generator=gen)
    t.testing.assert_close(ncc.loss(x, 3.0 * y + 7.0), ncc.loss(x, y))


def test_balanced_jacobian_vanishes_at_identity(coords):
    displacement = affine_displacement(coords, t.eye(3))

    loss = regularizers.balanced_jacobian_loss(coords, displacement)

    t.testing.assert_close(loss, t.tensor(0.0))


def test_balanced_jacobian_is_symmetric_in_volume_change(coords):
    expand = regularizers.balanced_jacobian_loss(
        coords, affine_displacement(coords, 2.0 ** (1 / 3) * t.eye(3))
    )
    shrink = regularizers.balanced_jacobian_loss(
        coords, affine_displacement(coords, 0.5 ** (1 / 3) * t.eye(3))
    )

    t.testing.assert_close(expand, shrink)
    assert expand > 0


def scaling(coords, volume_ratio):
    return affine_displacement(coords, volume_ratio ** (1 / 3) * t.eye(3))


def test_targeted_jacobian_equals_balanced_for_unit_targets(coords):
    displacement = scaling(coords, 1.7)

    targeted = regularizers.targeted_jacobian_loss(
        coords, displacement, t.ones(coords.shape[0])
    )
    balanced = regularizers.balanced_jacobian_loss(coords, displacement)

    assert t.equal(targeted, balanced)


def test_targeted_jacobian_vanishes_at_target(coords):
    loss = regularizers.targeted_jacobian_loss(
        coords, scaling(coords, 3.0), t.full((coords.shape[0],), 3.0)
    )

    t.testing.assert_close(loss, t.tensor(0.0), atol=1e-5, rtol=0)


def test_targeted_jacobian_is_symmetric_around_target(coords):
    target = t.full((coords.shape[0],), 2.0)

    over = regularizers.targeted_jacobian_loss(coords, scaling(coords, 4.0), target)
    under = regularizers.targeted_jacobian_loss(coords, scaling(coords, 1.0), target)

    t.testing.assert_close(over, under)
    assert over > 0


def test_bending_energy_vanishes_for_affine_maps(coords):
    matrix = t.tensor([[1.1, 0.2, 0.0], [-0.1, 0.9, 0.3], [0.05, 0.0, 1.2]])
    displacement = affine_displacement(coords, matrix)

    loss = regularizers.compute_bending_energy(coords, displacement)

    t.testing.assert_close(loss, t.tensor(0.0))


def test_bending_energy_penalizes_curvature(coords):
    displacement = t.stack([coords[:, 0] ** 2, 0 * coords[:, 1], 0 * coords[:, 2]], 1)

    loss = regularizers.compute_bending_energy(coords, displacement)

    # d2u_x/dx2 = 2 at every point: squared 4, averaged over the three
    # components of u
    t.testing.assert_close(loss, t.tensor(4.0 / 3))
