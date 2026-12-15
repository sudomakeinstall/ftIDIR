"""The POPI case shown in the paper and README, on a coronal slice through its
fastest-moving landmark: its landmarks, the methods' displacement fields
by their own inference, the slice's coordinates and the crop around
the lungs, shared by experiments/figures/readme_animation.py and
experiments/figures/tracking.py.
"""

# System
import pathlib as pl

# Third Party
import matplotlib
import numpy as np
import torch as t

# Internal
from ftidir import geometry, io
from ftidir.cli import consistency as consistency_cli

CASE = "case3"
FRAMES = 10
MARGIN_MM = 12
DIFFERENCE_HU = 400
DIFFERENCE_CMAP = matplotlib.colormaps["gray"]
# Inches each image extends under its neighbours, hiding antialiased seams
OVERLAP = 0.01
DEVICE = t.device("cuda" if t.cuda.is_available() else "cpu")


def read_landmarks(case_data: pl.Path, image: io.Image) -> np.ndarray:
    """Sampled landmarks (frame, landmark, zyx voxel)."""
    return np.stack(
        [
            io.read_landmarks(
                case_data / "landmarks" / "sampled" / f"{frame}.csv",
                image,
                physical=True,
            )
            for frame in range(FRAMES)
        ]
    )


def method_field(run: pl.Path, device=DEVICE):
    """Displacements between frames by the run's own inference: its networks,
    with Taylor inference if it infers so."""
    kind = "pairwise" if run.name.startswith("pairwise") else "sequence"
    return consistency_cli.method_displacements(kind, run, device, taylor=True)


def slice_coords(shape, row: int) -> t.Tensor:
    """Normalized coordinates of the coronal slice at row, z-major."""
    z, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[2]), indexing="ij")
    voxels = np.stack([z, np.full_like(z, row), x], -1).reshape(-1, 3)
    return geometry.voxels_to_unit(voxels, shape)


def lungs_crop(labels: np.ndarray, size) -> tuple:
    """z and x limits (voxels) around both lungs on a slice of lung labels,
    with MARGIN_MM to spare."""
    z, x = np.nonzero(labels > 0)
    margin = MARGIN_MM / size[[0, 2]]
    return (z.min() - margin[0], z.max() + margin[0]), (
        x.min() - margin[1],
        x.max() + margin[1],
    )
