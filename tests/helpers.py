# System
import pathlib as pl

# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import io

REPO = pl.Path(__file__).parents[1]
CONFIGS = REPO / "configs"


def gaussian_blob(center, shape, sigma=3.0) -> np.ndarray:
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    return np.exp(-np.sum((grid - np.array(center)) ** 2, -1) / (2 * sigma**2))


def rotation_about_z(degrees) -> np.ndarray:
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def oblique_image(array) -> io.Image:
    """Image on an anisotropic grid, rotated and offset from the world axes."""
    return io.Image(
        array=array,
        spacing=np.array([0.8, 1.2, 2.5]),
        origin=np.array([-10.0, 5.0, 30.0]),
        direction=rotation_about_z(30),
    )


def plain_image(array, spacing=(1.0, 1.0, 1.0)) -> io.Image:
    """Image at the origin, aligned with the world axes."""
    return io.Image(
        array=array,
        spacing=np.array(spacing),
        origin=np.zeros(3),
        direction=np.eye(3),
    )


def translation(*shift):
    return lambda coords: t.tensor(shift, dtype=t.float32).expand_as(coords)


def shifts_displacement(shifts):
    """Registration of frames whose content moves along the first axis by
    shifts (normalized), indexed by frame."""
    return lambda at, to: translation(shifts[to] - shifts[at], 0, 0)
