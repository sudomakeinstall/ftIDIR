# System
import dataclasses
import pathlib as pl

# Third Party
import numpy as np
import tomlkit as tk

# Internal
from ftidir import io

# Columns of each view's rotation (ITK order) along the displayed rows and
# down the displayed columns, as in the cine reformats of the same rotations.
VIEW_AXES = {"2ch": (2, 0), "3ch": (2, 0), "4ch": (0, 2), "sax": (0, 1)}
VIEW_NAMES = {
    "2ch": "two-chamber",
    "3ch": "three-chamber",
    "4ch": "four-chamber",
    "sax": "short-axis",
}


@dataclasses.dataclass(frozen=True)
class Plane:
    """A plane through center, with unit vectors right along the displayed rows
    and down the displayed columns, all in physical (LPS) millimetres."""

    center: np.ndarray
    right: np.ndarray
    down: np.ndarray

    def points(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Physical points at the given offsets in mm down and right."""
        return (
            self.center
            + np.asarray(rows)[..., None] * self.down
            + np.asarray(cols)[..., None] * self.right
        )

    def offsets(self, points: np.ndarray) -> np.ndarray:
        """In-plane (down, right) offsets in mm of physical points."""
        relative = np.asarray(points) - self.center
        return np.stack([relative @ self.down, relative @ self.right], -1)


def quaternion_matrix(quaternion) -> np.ndarray:
    """Rotation matrix of a quaternion [x, y, z, w], normalized first."""
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def itk_quaternion(quaternion, index_order: str) -> list[float]:
    """A quaternion of a rotation file in ITK (x = L, y = P, z = S) order; roma
    order (x = S, y = P, z = L) exchanges the first and last axes, a reflection
    that also reverses the rotation's sense."""
    if index_order == "itk":
        return list(quaternion)
    x, y, z, w = quaternion
    return [-z, -y, -x, w]


def read_rotations(path: pl.Path) -> dict[str, np.ndarray]:
    """Rotation matrices (ITK order) of the 2CH, 3CH, 4CH and SAX views of a
    cardio rotation file; SAX composes the vla and vla_2_sax steps."""
    data = tk.parse(pl.Path(path).expanduser().read_text()).unwrap()
    order = data["metadata"]["index_order"]
    steps = {
        step["name"]: quaternion_matrix(itk_quaternion(step["quaternion"], order))
        for step in data["angles_list"]
    }
    return {
        "2ch": steps["2ch"],
        "3ch": steps["3ch"],
        "4ch": steps["4ch"],
        "sax": steps["vla"] @ steps["vla_2_sax"],
    }


def centroid(mask: np.ndarray, image: io.Image) -> np.ndarray:
    """Physical centroid of a mask on the image's grid."""
    return io.voxel_to_physical(image, np.argwhere(mask).mean(0))


def interface(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Voxels of either mask that share a face with a voxel of the other."""
    found = np.zeros(a.shape, bool)
    for axis in range(a.ndim):
        lower = [slice(None)] * a.ndim
        upper = [slice(None)] * a.ndim
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        lower, upper = tuple(lower), tuple(upper)
        touching = (a[lower] & b[upper]) | (b[lower] & a[upper])
        found[lower] |= touching
        found[upper] |= touching
    return found


def view_planes(path: pl.Path, center: np.ndarray) -> dict[str, Plane]:
    """The views of a rotation file as planes through center."""
    return {
        view: Plane(
            center, rotation[:, VIEW_AXES[view][0]], rotation[:, VIEW_AXES[view][1]]
        )
        for view, rotation in read_rotations(path).items()
    }
