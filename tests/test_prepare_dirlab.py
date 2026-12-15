# Third Party
import numpy as np
import pytest

# Internal
from ftidir import io

pytest.importorskip("lungmask")
import experiments.prepare.dirlab as prepare_dirlab  # noqa: E402


def test_pack_members_find_both_naming_schemes():
    names = [
        "Case1Pack/ExtremePhases/Case1_300_T00_xyz.txt",
        "Case1Pack/Images/case1_T50_s.img",
        "Case2Pack/Images/case2_T90-ssm.img",
        "Case10Pack/extremePhases/case10_dirLab300_T50_xyz.txt",
        "Case10Pack/Images/case10_T10.img",
        "Case10Pack/Sampled4D/case10_4D-75_T40.txt",
        "Case10Pack/Images/",
    ]

    found = prepare_dirlab.pack_members(names)

    assert found["images"] == {
        5: "Case1Pack/Images/case1_T50_s.img",
        9: "Case2Pack/Images/case2_T90-ssm.img",
        1: "Case10Pack/Images/case10_T10.img",
    }
    assert sorted(found["extreme"]) == [0, 5]
    assert found["sampled"] == {4: "Case10Pack/Sampled4D/case10_4D-75_T40.txt"}


def test_raw_images_are_little_endian_hu_plus_1024():
    values = np.array([1024, 0, 2024, 1000], "<i2")

    image = prepare_dirlab.read_raw(values.tobytes(), (1, 2, 2))

    np.testing.assert_array_equal(image, [[[0, -1024], [1000, -24]]])


def test_landmarks_are_zero_based_zyx_and_physical():
    text = " 296\t 301\t 65\t\r\n1\t2\t3\r\n"

    voxels = prepare_dirlab.read_dirlab_landmarks(text)
    image = prepare_dirlab.frame_image(np.zeros((4, 4, 4)), (0.97, 0.97, 2.5))

    np.testing.assert_array_equal(voxels, [[64, 300, 295], [2, 1, 0]])
    np.testing.assert_allclose(
        io.voxel_to_physical(image, voxels[1:]), [[0.0, 0.97, -5.0]]
    )


def test_frames_stack_into_a_4d_image():
    frames = [
        prepare_dirlab.frame_image(np.full((2, 3, 4), i), (1.1, 1.1, 2.5))
        for i in range(3)
    ]

    stacked = prepare_dirlab.stack_frames(frames)

    assert stacked.array.shape == (3, 2, 3, 4)
    np.testing.assert_allclose(stacked.spacing, [1.1, 1.1, 2.5, 1.0])
