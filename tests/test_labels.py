# Third Party
import numpy as np
import pytest

# Internal
import tests.helpers as helpers
from ftidir import io, labels

SHAPE = (6, 7, 8)


def label_volume():
    rng = np.random.default_rng(0)
    return rng.integers(0, 4, SHAPE).astype(np.uint8)


def constant_field(image, vector_xyz):
    return image.with_array(np.broadcast_to(vector_xyz, (*SHAPE, 3)).copy())


def test_read_label_names():
    names = labels.read_label_names(helpers.CONFIGS / "ccta_labels.txt")

    assert names == {
        1: "Myo",
        2: "LA",
        3: "LVOT",
        4: "RA",
        5: "RV",
        6: "LV",
        7: "AAo",
        8: "TB",
        9: "Root",
    }


def test_read_labels_rounds_float_files(tmp_path):
    image = helpers.oblique_image(label_volume().astype(np.float32))
    io.write_image(image, tmp_path / "labels.nii.gz")

    loaded = labels.read_labels(tmp_path / "labels.nii.gz")

    assert loaded.array.dtype == np.uint8
    np.testing.assert_array_equal(loaded.array, image.array)


def test_zero_field_reproduces_labels():
    image = helpers.oblique_image(label_volume())

    warped = labels.warp_labels(image, constant_field(image, np.zeros(3)))

    np.testing.assert_array_equal(warped.array, image.array)
    assert io.same_grid(warped, image)


def test_one_voxel_field_samples_the_next_voxel():
    image = helpers.oblique_image(label_volume())
    one_voxel_along_x = image.direction[:, 0] * image.spacing[0]

    warped = labels.warp_labels(image, constant_field(image, one_voxel_along_x))

    np.testing.assert_array_equal(warped.array[..., :-1], image.array[..., 1:])
    np.testing.assert_array_equal(warped.array[..., -1], 0)


def test_dice():
    a = np.array([0, 1, 1, 2, 2, 2])
    b = np.array([0, 1, 2, 2, 2, 2])

    scores = labels.dice(a, b, {1: "one", 2: "two", 3: "absent"})

    assert scores["one"] == pytest.approx(2 / 3)
    assert scores["two"] == pytest.approx(6 / 7)
    assert np.isnan(scores["absent"])
    assert scores["mean"] == pytest.approx((2 / 3 + 6 / 7) / 2)


def test_read_evaluated_label_names_merge_the_lv_and_drop_the_aorta():
    names = labels.read_label_names(helpers.CONFIGS / "ccta_labels_evaluated.txt")

    assert labels.structures(names) == {
        "Myo": [1],
        "LA": [2],
        "LV": [3, 6, 8],
        "RA": [4],
        "RV": [5],
        "Root": [9],
    }


def test_dice_merges_labels_that_share_a_name():
    a = np.array([0, 1, 1, 2, 2, 3])
    b = np.array([0, 2, 2, 1, 1, 3])

    scores = labels.dice(a, b, {1: "joint", 2: "joint", 3: "other"})

    assert scores == {"joint": 1.0, "other": 1.0, "mean": 1.0}


def test_surface_metrics_merge_labels_that_share_a_name():
    a = np.zeros((6, 6, 6), np.uint8)
    a[1:5, 1:5, 1:3] = 1
    a[1:5, 1:5, 3:5] = 2
    b = np.where(a > 0, 3 - a, 0).astype(np.uint8)

    metrics = labels.surface_metrics(a, b, np.ones(3), {1: "cube", 2: "cube"})

    assert metrics["hd95"]["cube"] == pytest.approx(0)


def test_numbered_names_skip_background():
    names = labels.numbered_names(np.array([0, 2]), np.array([3, 0]))

    assert names == {2: "2", 3: "3"}


def test_volume_ratios_reject_missing_group():
    with pytest.raises(ValueError, match="missing"):
        labels.volume_ratios(np.array([1, 0]), np.array([0, 0]), [[1]])


def test_volume_ratios_pool_groups():
    source = np.array([1, 1, 2, 2, 2, 0])
    target = np.array([1, 2, 0, 0, 0, 0])

    assert labels.volume_ratios(source, target, [[1], [1, 2]]) == [2.0, 2.5]


def test_jacobian_determinant_of_affine_field():
    image = helpers.oblique_image(np.zeros(SHAPE, np.float32))
    matrix = np.array([[1.2, 0.1, 0.0], [0.0, 0.9, 0.2], [0.1, 0.0, 1.1]])
    grid = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1)
    points = io.voxel_to_physical(image, grid)
    field = image.with_array((points - points.mean((0, 1, 2))) @ (matrix - np.eye(3)).T)

    determinant = labels.jacobian_determinant(field)

    np.testing.assert_allclose(determinant, np.linalg.det(matrix), rtol=1e-6)


def test_median_jacobians_per_structure():
    determinant = np.array([1.0, 2.0, 3.0, 5.0])
    label_map = np.array([1, 1, 1, 2])

    medians = labels.median_jacobians(determinant, label_map, {1: "a", 2: "b", 3: "c"})

    assert medians["a"] == 2.0
    assert medians["b"] == 5.0
    assert np.isnan(medians["c"])


def test_group_map_indexes_pooled_groups():
    label_map = np.array([0, 1, 2, 3, 6, 8])

    groups_of = labels.group_map(label_map, [[6, 8], [2]])

    np.testing.assert_array_equal(groups_of, [0, 0, 2, 0, 1, 1])


def affine_field(image, matrix):
    grid = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1)
    points = io.voxel_to_physical(image, grid)
    return image.with_array((points - points.mean((0, 1, 2))) @ (matrix - np.eye(3)).T)


def test_folded_fraction_counts_labelled_voxels_with_negative_determinant():
    image = helpers.oblique_image(label_volume())
    flip = affine_field(image, np.diag([-1.0, 1.0, 1.0]))
    identity = affine_field(image, np.eye(3))
    names = {1: "a", 2: "b", 3: "c"}

    metrics, _ = labels.evaluate_fields(image, image, flip, identity, names)

    assert metrics["folded_fraction"] == {
        "target_to_source": 1.0,
        "source_to_target": 0.0,
    }


def test_det3_matches_numpy():
    matrices = np.random.default_rng(0).normal(size=(50, 3, 3))

    np.testing.assert_allclose(labels.det3(matrices), np.linalg.det(matrices))


def test_float32_jacobian_determinant_matches_float64_reference():
    image = helpers.oblique_image(np.zeros(SHAPE, np.float32))
    rng = np.random.default_rng(0)
    field = image.with_array(rng.normal(scale=0.3, size=(*SHAPE, 3)).astype(np.float32))
    grads = np.stack(np.gradient(field.array.astype(float), axis=(2, 1, 0)), -1)
    reference = np.linalg.det(
        np.eye(3) + grads @ np.linalg.inv(field.direction * field.spacing)
    )

    determinant = labels.jacobian_determinant(field)

    assert determinant.dtype == np.float32
    np.testing.assert_allclose(determinant, reference, rtol=1e-5, atol=1e-5)


def test_surface_of_a_cube_is_its_shell():
    mask = np.zeros((5, 5, 5), bool)
    mask[1:4, 1:4, 1:4] = True

    shell = labels.surface(mask)

    assert shell.sum() == 27 - 1
    assert not shell[2, 2, 2]


def test_surface_includes_voxels_on_the_array_border():
    mask = np.ones((3, 3, 3), bool)

    assert labels.surface(mask).sum() == 26


def test_surface_distances_of_identical_masks_are_zero():
    mask = np.zeros((6, 6, 6), bool)
    mask[1:5, 1:5, 1:5] = True

    distances = labels.surface_distances(mask, mask, np.array([1.0, 1.0, 1.0]))

    assert np.allclose(distances, 0)


def test_surface_distances_of_a_shifted_slab_follow_the_spacing():
    a = np.zeros((10, 4, 4), bool)
    a[2:5] = True
    b = np.roll(a, 2, axis=0)

    distances = labels.surface_distances(a, b, np.array([2.5, 1.0, 1.0]))

    assert distances.max() == pytest.approx(2 * 2.5)


def test_surface_distances_need_both_structures():
    a = np.zeros((4, 4, 4), bool)
    a[1, 1, 1] = True

    assert labels.surface_distances(a, np.zeros_like(a), np.ones(3)) is None


def test_surface_metrics_mean_skips_missing_structures():
    a = np.zeros((6, 6, 6), np.uint8)
    a[1:5, 1:5, 1:5] = 1

    metrics = labels.surface_metrics(a, a, np.ones(3), {1: "cube", 2: "absent"})

    assert metrics["hd95"]["cube"] == pytest.approx(0)
    assert np.isnan(metrics["assd"]["absent"])
    assert metrics["hd95"]["mean"] == pytest.approx(0)


def ball(radius, shape=(21, 21, 21)):
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    return np.linalg.norm(grid - np.array(shape) // 2, axis=-1) <= radius


def test_signed_distance_is_negative_inside_and_normalized():
    distance = labels.signed_distance(ball(5), np.ones(3), clip_mm=4)

    assert distance[10, 10, 10] == -1
    assert (distance[ball(5)] <= 0).all()
    assert (distance[~ball(5)] > 0).all()
    assert distance.min() == -1 and distance.max() == 1
    assert distance[10, 10, 17] == pytest.approx(2 / 4, abs=0.1)


def test_signed_distance_uses_the_spacing():
    mask = np.zeros((21, 21, 21), bool)
    mask[:, :, :5] = True

    distance = labels.signed_distance(mask, np.array([1.0, 1.0, 2.0]), clip_mm=20)

    np.testing.assert_allclose(distance[10, 10, 4:8], [0, 0.1, 0.2, 0.3], atol=1e-6)


def test_signed_distance_rejects_an_empty_mask():
    with pytest.raises(ValueError, match="empty"):
        labels.signed_distance(np.zeros((4, 4, 4), bool), np.ones(3), 20)


def test_distance_channels_pool_label_groups():
    label_map = np.zeros((21, 21, 21), np.uint8)
    label_map[ball(5)] = 1
    label_map[ball(3)] = 2

    union = labels.distance_channels(label_map, np.ones(3), None, 20)
    grouped = labels.distance_channels(label_map, np.ones(3), [[1], [1, 2]], 20)

    assert union.shape == (1, 21, 21, 21) and grouped.shape == (2, 21, 21, 21)
    np.testing.assert_array_equal(union[0], grouped[1])
    assert grouped[0][10, 10, 10] > 0
