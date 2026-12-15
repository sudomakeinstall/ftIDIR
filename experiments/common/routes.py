"""Following points of one frame of a sequence to another, directly or
sequentially through every frame in between."""

# System
from collections.abc import Callable

# Third Party
import torch as t

# Internal
from ftidir.consistency import Displacement

BATCH = 2**19


def frames_between(start: int, end: int, frame_count: int, sequential: bool):
    """Frames visited from start to end: both alone if direct, otherwise every
    frame in between, stepping towards end the short way along the sequence
    order (forward if end > start, backward otherwise)."""
    if start == end:
        return [start]
    if not sequential:
        return [start, end]
    step = 1 if end > start else -1
    return list(range(start, end + step, step))


def follow(
    displacement: Callable[[int, int], Displacement],
    frames: list[int],
    coords: t.Tensor,
) -> t.Tensor:
    """Points of frames[0] moved through each frame of frames in turn."""
    for at, to in zip(frames, frames[1:], strict=False):
        step = displacement(at, to)
        coords = coords + t.cat([step(batch) for batch in t.split(coords, BATCH)])
    return coords
