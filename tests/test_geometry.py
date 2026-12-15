# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import geometry


def test_trilinear_matches_grid_sample():
    gen = t.Generator().manual_seed(0)
    volume = t.rand(7, 9, 11, generator=gen)
    coords = t.rand(500, 3, generator=gen) * 2 - 1

    ours = geometry.sample(volume, coords)
    reference = t.nn.functional.grid_sample(
        volume[None, None],
        t.flip(coords, [-1])[None, None, None],
        align_corners=True,
    ).flatten()

    t.testing.assert_close(ours, reference)


def test_trilinear_exact_at_voxel_centers():
    volume = t.arange(4 * 5 * 6, dtype=t.float32).reshape(4, 5, 6)
    coords = geometry.make_masked_coordinate_tensor(np.ones(volume.shape))

    sampled = geometry.sample(volume, coords)

    t.testing.assert_close(sampled, volume.flatten())


def test_masked_coordinate_tensor_selects_mask_voxels():
    mask = np.zeros((4, 5, 6))
    mask[1, 2, 3] = 1
    mask[3, 4, 5] = 1

    coords = geometry.make_masked_coordinate_tensor(mask)

    expected = t.tensor([[1 / 3 * 2 - 1, 0.0, 0.2], [1.0, 1.0, 1.0]])
    t.testing.assert_close(coords, expected)


def test_jacobian_of_affine_map_is_exact():
    matrix = t.tensor([[1.1, 0.2, 0.0], [-0.1, 0.9, 0.3], [0.05, 0.0, 1.2]])
    coords = t.rand(20, 3).requires_grad_(True)
    output = coords @ matrix.T + 0.5

    jac = geometry.compute_jacobian_matrix(coords, output, add_identity=False)
    jac_plus_identity = geometry.compute_jacobian_matrix(coords, output)

    t.testing.assert_close(jac, matrix.expand(20, 3, 3))
    t.testing.assert_close(jac_plus_identity, (matrix + t.eye(3)).expand(20, 3, 3))


def test_landmark_conversion_round_trip():
    shape = (40, 50, 60)
    landmarks = np.array([[0.0, 0.0, 0.0], [39.0, 49.0, 59.0], [12.5, 3.0, 44.0]])

    coords = geometry.voxels_to_unit(landmarks, shape)
    back = geometry.unit_to_voxels(coords, shape).numpy()

    np.testing.assert_allclose(back, landmarks, atol=1e-4)


def test_landmark_conversion_matches_coordinate_grid():
    shape = (40, 50, 60)
    grid = geometry.make_masked_coordinate_tensor(np.ones(shape))
    voxel = np.array([[39, 49, 59]])

    coords = geometry.voxels_to_unit(voxel, shape)
    flat_index = np.ravel_multi_index(tuple(voxel.T), shape)

    t.testing.assert_close(coords, grid[flat_index])


def test_coorddiffs_to_voxels_matches_voxel_spacing():
    shape = (40, 50, 60)
    one_voxel = t.tensor([[2 / (s - 1) for s in shape]])

    voxels = geometry.coorddiffs_to_voxels(one_voxel, shape)

    t.testing.assert_close(voxels, t.ones(1, 3))


def test_landmarks_with_reversed_strides_convert():
    landmarks = np.array([[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]])[:, ::-1]

    coords = geometry.voxels_to_unit(landmarks, (10, 10, 10))

    back = geometry.unit_to_voxels(coords, (10, 10, 10)).numpy()
    np.testing.assert_allclose(back, landmarks, atol=1e-5)


def test_frame_interpolation_equals_per_frame_interpolation_exactly():
    gen = t.Generator().manual_seed(0)
    stack = t.rand(3, 7, 9, 11, generator=gen)
    frames = t.randint(3, (200,), generator=gen)
    points = (t.rand(200, 3, generator=gen) * 2 - 1).requires_grad_(True)
    expected_points = points.detach().clone().requires_grad_(True)

    values = geometry.sample_frames(stack, frames, points)
    values.square().sum().backward()
    expected = t.zeros(200)
    for frame in range(3):
        chosen = frames == frame
        expected[chosen] = geometry.sample(stack[frame], expected_points[chosen])
    expected.square().sum().backward()

    assert t.equal(values, expected)
    assert t.equal(points.grad, expected_points.grad)


def test_sample_indices_draws_count_indices_below_available():
    indices = geometry.sample_indices(1000, 50, "cpu")

    assert indices.shape == (50,)
    assert indices.min() >= 0 and indices.max() < 1000


def test_sample_indices_take_each_index_once_when_count_covers_them():
    indices = geometry.sample_indices(7, 20, "cpu")

    assert sorted(indices.tolist()) == list(range(7))
