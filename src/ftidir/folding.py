"""Folding of a registration: voxels where the Jacobian determinant of its
transformation, from central differences on the voxel grid as in Learn2Reg,
is not positive."""

# System
from collections.abc import Callable

# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import geometry
from ftidir.consistency import Displacement

BATCH = 2**18
LOG_FLOOR = 1e-9


def bounding_box(mask: np.ndarray) -> tuple[slice, ...]:
    """Slices around the mask's nonzero voxels, a voxel wider on each side
    where the image allows, so that the mask gets central differences."""
    return tuple(
        slice(max(int(index.min()) - 1, 0), min(int(index.max()) + 2, size))
        for index, size in zip(np.nonzero(mask), mask.shape, strict=True)
    )


@t.no_grad()
def determinants(displacement: Displacement, mask: np.ndarray, device) -> t.Tensor:
    """Jacobian determinant of the transformation at each nonzero voxel of
    the mask, from its displacement in voxels on the voxel grid."""
    box = bounding_box(mask)
    axes = [t.arange(s.start, s.stop, dtype=t.float32) for s in box]
    voxels = t.stack(t.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    coords = geometry.voxels_to_unit(voxels, mask.shape).to(device)
    moved = t.cat([displacement(batch) for batch in t.split(coords, BATCH)])
    moved = geometry.coorddiffs_to_voxels(moved, mask.shape)
    grid = moved.reshape(*(len(axis) for axis in axes), 3)
    gradient = t.stack(t.gradient(grid, dim=(0, 1, 2)), -1)
    dets = t.linalg.det(t.eye(3, device=device) + gradient)
    return dets[t.as_tensor(mask[box] > 0, device=device)]


def stats(dets: t.Tensor) -> dict:
    """Share and count of folded voxels, the smallest determinant and the
    standard deviation of its log, clamped at LOG_FLOOR as in Learn2Reg."""
    folded = int((dets <= 0).sum())
    return {
        "folded_fraction": folded / dets.numel(),
        "folded_count": folded,
        "voxels": dets.numel(),
        "min_det": float(dets.min()),
        "sd_log_det": float(dets.clamp_min(LOG_FLOOR).log().std()),
    }


def evaluate(
    displacement: Callable[[int, int], Displacement],
    masks: dict[int, np.ndarray],
    pairs: list[tuple[int, int]],
    device,
) -> list[dict]:
    """Folding of both directions of each pair, over the mask of the frame
    each starts from, in the order of consistency.evaluate's inverse errors."""
    return [
        {
            "at": at,
            "to": to,
            **stats(determinants(displacement(at, to), masks[at], device)),
        }
        for source, target in pairs
        for at, to in [(source, target), (target, source)]
    ]
