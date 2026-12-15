# System
import math

# Third Party
import numpy as np

# Internal
import experiments.common.planes as planes
from ftidir import io


def oblique_image(shape=(4, 5, 6)) -> io.Image:
    angle = 0.3
    direction = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, -1],
        ]
    )
    return io.Image(
        array=np.zeros(shape),
        spacing=np.array([0.5, 0.7, 2.0]),
        origin=np.array([10.0, -20.0, 5.0]),
        direction=direction,
    )


def test_quaternion_matrix_is_a_rotation_about_its_axis():
    half = math.pi / 4
    rotation = planes.quaternion_matrix([0, 0, math.sin(half), math.cos(half)])

    np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)


def test_roma_quaternion_is_the_reflected_itk_rotation():
    roma = [0.1, -0.4, 0.3, 0.85]
    exchange = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])

    itk = planes.quaternion_matrix(planes.itk_quaternion(roma, "roma"))

    np.testing.assert_allclose(
        itk, exchange @ planes.quaternion_matrix(roma) @ exchange, atol=1e-12
    )
    assert planes.itk_quaternion(roma, "itk") == roma


def test_centroid_of_a_single_voxel_is_its_position():
    image = oblique_image()
    mask = np.zeros(image.array.shape, bool)
    mask[2, 3, 4] = True

    np.testing.assert_allclose(
        planes.centroid(mask, image), io.voxel_to_physical(image, [2, 3, 4])
    )


def test_plane_offsets_invert_points():
    plane = planes.Plane(
        np.array([1.0, 2, 3]), np.array([1.0, 0, 0]), np.array([0, 0.6, 0.8])
    )
    rows, cols = np.array([-2.0, 0, 4]), np.array([1.0, 3, -5])

    np.testing.assert_allclose(
        plane.offsets(plane.points(rows, cols)), np.stack([rows, cols], 1)
    )


def test_view_planes_read_a_rotation_file(tmp_path):
    identity = "quaternion = [0.0, 0.0, 0.0, 1.0]"
    quarter = (
        f"quaternion = [0.0, 0.0, {math.sin(math.pi / 4)}, {math.cos(math.pi / 4)}]"
    )
    steps = {"vla": identity, "vla_2_sax": quarter}
    steps |= {view: identity for view in ["2ch", "3ch", "4ch"]}
    text = '[metadata]\nindex_order = "itk"\n' + "".join(
        f'\n[[angles_list]]\nname = "{name}"\n{q}\n' for name, q in steps.items()
    )
    path = tmp_path / "0.toml"
    path.write_text(text)

    views = planes.view_planes(path, np.zeros(3))

    np.testing.assert_allclose(views["4ch"].right, [1, 0, 0])
    np.testing.assert_allclose(views["4ch"].down, [0, 0, 1])
    np.testing.assert_allclose(views["2ch"].right, [0, 0, 1])
    np.testing.assert_allclose(views["sax"].right, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(views["sax"].down, [-1, 0, 0], atol=1e-12)


def test_interface_marks_the_touching_faces_of_both_masks():
    a = np.zeros((4, 4, 4), bool)
    b = np.zeros((4, 4, 4), bool)
    a[0:2], b[2:4] = True, True
    b[3, 3, 3] = False

    found = planes.interface(a, b)

    assert found[1].all() and found[2].all()
    assert not found[0].any() and not found[3].any()


def test_interface_ignores_masks_that_only_touch_at_an_edge():
    a = np.zeros((3, 3, 3), bool)
    b = np.zeros((3, 3, 3), bool)
    a[0, 0, 0], b[1, 1, 0] = True, True

    assert not planes.interface(a, b).any()
