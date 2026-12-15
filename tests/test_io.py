# System
import pathlib as pl

# Third Party
import itk
import numpy as np
import pytest

# Internal
import tests.helpers as helpers
from ftidir import config, io
from ftidir.cli import register


def smooth_volume(shape=(12, 14, 16)):
    z, y, x = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    volume = np.sin(0.4 * z) + np.cos(0.3 * y) + 0.05 * x**2
    return volume.astype(np.float32)


def test_write_read_round_trip_preserves_geometry(tmp_path):
    image = helpers.oblique_image(smooth_volume())
    path = tmp_path / "image.nii.gz"

    io.write_image(image, path)
    loaded = io.read_image(path)

    np.testing.assert_allclose(loaded.array, image.array, atol=1e-5)
    np.testing.assert_allclose(loaded.spacing, image.spacing, atol=1e-5)
    np.testing.assert_allclose(loaded.origin, image.origin, atol=1e-5)
    np.testing.assert_allclose(loaded.direction, image.direction, atol=1e-5)


def test_voxel_size_is_zyx():
    image = helpers.oblique_image(smooth_volume())

    np.testing.assert_allclose(image.voxel_size_zyx, [2.5, 1.2, 0.8])


def test_voxel_to_physical_matches_itk(tmp_path):
    image = helpers.oblique_image(smooth_volume())
    path = tmp_path / "image.nii.gz"
    io.write_image(image, path)
    itk_image = itk.imread(str(path), itk.F)
    voxel_zyx = np.array([3.0, 5.0, 7.0])

    index = itk.ContinuousIndex[itk.D, 3]()
    for axis, value in enumerate(voxel_zyx[::-1]):
        index.SetElement(axis, value)
    expected = itk_image.TransformContinuousIndexToPhysicalPoint(index)

    np.testing.assert_allclose(
        io.voxel_to_physical(image, voxel_zyx), np.array(expected), atol=1e-4
    )


def test_voxel_physical_round_trip():
    image = helpers.oblique_image(smooth_volume())
    voxels = np.array([[0.0, 0.0, 0.0], [11.0, 13.0, 15.0], [2.5, 7.25, 3.0]])

    back = io.physical_to_voxel(image, io.voxel_to_physical(image, voxels))

    np.testing.assert_allclose(back, voxels, atol=1e-9)


def test_physical_landmarks_are_converted_to_voxels(tmp_path):
    image = helpers.oblique_image(smooth_volume())
    voxels = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    path = tmp_path / "landmarks.csv"
    np.savetxt(path, io.voxel_to_physical(image, voxels), delimiter=",")

    loaded = io.read_landmarks(path, image, physical=True)

    np.testing.assert_allclose(loaded, voxels, atol=1e-9)


def test_exported_displacement_field_follows_itk_convention(tmp_path):
    """ITK resampling computes output(p) = input(T(p)), so a field on the target
    grid must map each target voxel's point to the source point it samples."""
    shift_zyx = np.array([2.0, -1.0, 3.0])
    target = helpers.oblique_image(smooth_volume())
    field_vox = np.broadcast_to(shift_zyx, (*target.array.shape, 3))
    path = tmp_path / "field.nii.gz"
    io.write_image(io.displacement_field(target, field_vox), path)

    transform = itk.DisplacementFieldTransform[itk.F, 3].New()
    transform.SetDisplacementField(itk.imread(str(path), itk.Vector[itk.F, 3]))
    field = io.read_displacement_field(path)
    np.testing.assert_allclose(
        io.physical_to_voxel(target, target.origin + field.array[4, 6, 5]),
        shift_zyx,
        atol=1e-4,
    )
    voxel = np.array([4.0, 6.0, 5.0])
    mapped = transform.TransformPoint(io.voxel_to_physical(target, voxel).tolist())

    np.testing.assert_allclose(
        io.physical_to_voxel(target, np.array(mapped)), voxel + shift_zyx, atol=1e-4
    )


def test_require_same_grid_rejects_mismatched_geometry():
    image = helpers.oblique_image(smooth_volume())
    moved = io.Image(image.array, image.spacing, image.origin + 1, image.direction)

    io.require_same_grid(a=image, b=image)
    with pytest.raises(ValueError, match="same voxel grid"):
        io.require_same_grid(a=image, b=moved)


def test_read_mask_binarizes(tmp_path):
    image = helpers.oblique_image(np.array([[[0.0, 0.5], [2.0, 0.0]]]))
    path = tmp_path / "mask.nii.gz"
    io.write_image(image, path)

    mask = io.read_mask(path)

    np.testing.assert_array_equal(mask.array, [[[0, 1], [1, 0]]])


def test_read_mask_keeps_selected_labels(tmp_path):
    image = helpers.oblique_image(np.array([[[0.0, 1.0], [2.0, 3.0]]]))
    path = tmp_path / "labels.nii.gz"
    io.write_image(image, path)

    mask = io.read_mask(path, labels=[1, 3])

    np.testing.assert_array_equal(mask.array, [[[0, 1], [0, 1]]])


def test_dilation_uses_physical_spacing():
    array = np.zeros((5, 5, 5), np.uint8)
    array[2, 2, 2] = 1
    mask = helpers.plain_image(array, spacing=(1.0, 1.0, 2.0))

    dilated = io.dilate(mask, 1.5).array

    assert dilated[2, 2, 3] and dilated[2, 3, 2] and dilated[2, 3, 3]
    assert not dilated[3, 2, 2]
    assert not dilated[2, 2, 4]
    assert dilated.sum() == 9


def image_4d(frames=4, time_coupling=0.0):
    direction = np.eye(4)
    direction[:3, :3] = helpers.rotation_about_z(30)
    direction[3, 0] = time_coupling
    return io.Image(
        array=np.stack([smooth_volume() + i for i in range(frames)]).astype(np.float32),
        spacing=np.array([0.8, 1.2, 2.5, 1.0]),
        origin=np.array([-10.0, 5.0, 30.0, 0.0]),
        direction=direction,
    )


def test_read_image_frame_matches_3d_frame(tmp_path):
    path_4d, path_3d = tmp_path / "4d.nii.gz", tmp_path / "3d.nii.gz"
    io.write_image(image_4d(), path_4d)
    io.write_image(helpers.oblique_image(smooth_volume() + 2), path_3d)

    frame = io.read_image(path_4d, frame=2)
    expected = io.read_image(path_3d)

    np.testing.assert_allclose(frame.array, expected.array, atol=1e-5)
    assert io.same_grid(frame, expected)


def test_read_image_4d_requires_frame(tmp_path):
    path = tmp_path / "4d.nii.gz"
    io.write_image(image_4d(), path)

    with pytest.raises(ValueError, match="frame index is required"):
        io.read_image(path)


def test_read_image_3d_rejects_frame(tmp_path):
    path = tmp_path / "3d.nii.gz"
    io.write_image(helpers.oblique_image(smooth_volume()), path)

    with pytest.raises(ValueError, match="invalid"):
        io.read_image(path, frame=0)


@pytest.mark.parametrize("frame", [-1, 4])
def test_select_frame_rejects_out_of_range(frame):
    with pytest.raises(ValueError, match="out of range"):
        io.select_frame(image_4d(), frame)


def test_select_frame_rejects_time_coupled_direction():
    with pytest.raises(ValueError, match="mixes the time axis"):
        io.select_frame(image_4d(time_coupling=0.1), 0)


def test_read_frames_matches_single_frames(tmp_path):
    path = tmp_path / "4d.nii.gz"
    io.write_image(image_4d(), path)

    frames = io.read_frames(path)

    assert len(frames) == image_4d().array.shape[0]
    for number in [0, 2]:
        single = io.read_image(path, frame=number)
        np.testing.assert_array_equal(frames[number].array, single.array)
        assert io.same_grid(frames[number], single)


def test_read_frames_rejects_3d(tmp_path):
    path = tmp_path / "3d.nii.gz"
    io.write_image(helpers.oblique_image(smooth_volume()), path)

    with pytest.raises(ValueError, match="4D"):
        io.read_frames(path)


def test_frame_count_reads_header(tmp_path):
    path = tmp_path / "4d.nii.gz"
    io.write_image(image_4d(frames=3), path)

    assert io.frame_count(path) == 3


def test_read_image_pair_reads_frames_of_one_file(tmp_path):
    path = tmp_path / "4d.nii.gz"
    io.write_image(image_4d(), path)

    a, b = io.read_image_pair(path, 3, path, 1)

    np.testing.assert_array_equal(a.array, io.read_image(path, 3).array)
    np.testing.assert_array_equal(b.array, io.read_image(path, 1).array)
    assert io.same_grid(a, io.read_image(path, 3))


def test_displacement_field_matches_float64_conversion():
    image = helpers.oblique_image(smooth_volume())
    displacement = np.random.default_rng(0).normal(size=(*image.array.shape, 3))

    field = io.displacement_field(image, displacement.astype(np.float32))

    assert field.array.dtype == np.float32
    np.testing.assert_allclose(
        field.array,
        io.voxel_displacement_to_physical(image, displacement),
        rtol=1e-5,
        atol=1e-5,
    )


def test_landmark_paths_expand_the_home_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    np.savetxt(tmp_path / "points.csv", [[1.0, 2.0, 3.0]], delimiter=",")

    landmarks = io.read_landmarks(pl.Path("~/points.csv"))

    np.testing.assert_array_equal(landmarks, [[1.0, 2.0, 3.0]])


def test_clip_intensity_clips_to_the_window():
    image = helpers.plain_image(np.array([[[-1500.0, -500.0, 200.0]]]))

    clipped = io.clip_intensity(image, (-1000, -100))

    np.testing.assert_array_equal(clipped.array, [[[-1000.0, -500.0, -100.0]]])
    assert io.clip_intensity(image, None) is image


def test_read_pair_clips_both_images(tmp_path):
    for name, value in [("a", -8192.0), ("b", 40000.0)]:
        array = np.full((3, 4, 5), 100.0)
        array[1, 2, 3] = value
        io.write_image(
            helpers.plain_image(array),
            tmp_path / f"{name}.nii.gz",
        )
    pair_io = config.PairIOConfig(
        img_source=tmp_path / "a.nii.gz",
        img_target=tmp_path / "b.nii.gz",
        intensity_clip=(-1024, 3071),
        out_dir=tmp_path,
    )

    source, target, _ = register.read_pair(pair_io)

    assert source.array.min() == -1024
    assert target.array.max() == 3071
