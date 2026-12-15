"""A cardiac sequence sampled on the ED cine planes (cardio rotations of ED
through the ED mitral annulus), cropped to the heart over the cycle."""

# System
import pathlib as pl

# Third Party
import numpy as np
import torch as t

# Internal
import experiments.common.planes as planes
from ftidir import config, consistency, geometry, io, labels, model

CHAMBERS = ["Myo", "LV", "RV", "LA", "RA"]
PIXEL_MM = 0.5
SEARCH_MM = 100.0
MARGIN_MM = 6.0
SEARCH = np.arange(-SEARCH_MM, SEARCH_MM, PIXEL_MM)


def crop(inside: np.ndarray, offsets: np.ndarray, margin: float):
    """Offsets in mm down and right of the box around the inside pixels of a
    square grid with the given offsets along each side, widened by margin
    mm."""
    rows, cols = np.nonzero(inside)
    return tuple(
        np.arange(
            offsets[found.min()] - margin, offsets[found.max()] + margin, PIXEL_MM
        )
        for found in (rows, cols)
    )


def box_union(boxes: list[tuple[np.ndarray, np.ndarray]]):
    """Row and column offsets in mm spanning every (rows, cols) box."""
    low = np.min([[rows[0], cols[0]] for rows, cols in boxes], 0)
    high = np.max([[rows[-1], cols[-1]] for rows, cols in boxes], 0)
    return tuple(
        np.arange(start, stop + PIXEL_MM / 2, PIXEL_MM)
        for start, stop in zip(low, high, strict=True)
    )


def square(rows: np.ndarray, cols: np.ndarray):
    """The offsets widened on the shorter side, about its middle, to a square."""
    side = max(len(rows), len(cols))

    def widened(offsets: np.ndarray) -> np.ndarray:
        start = offsets[0] - (side - len(offsets)) // 2 * PIXEL_MM
        return start + np.arange(side) * PIXEL_MM

    return widened(rows), widened(cols)


def in_volume(coords: t.Tensor) -> t.Tensor:
    """Whether normalized zyx coordinates lie within the image, so that
    samples outside its field of view can be left blank."""
    return (coords.abs() <= 1).all(1)


class Sequence:
    """A study subject's frames, labels and ED cine planes."""

    def __init__(self, study: config.StudyConfig, subject_name: str, method_name: str):
        self.device = model.resolve_device("auto")
        subject = next(s for s in study.subjects if s.name == subject_name)
        method = next(m for m in study.methods if m.name == method_name)
        seq_io = study.subject_io(subject, method, [])
        frames = io.read_frames(seq_io.img)
        self.grid = frames[0]
        self.shape = frames[0].array.shape
        self.frame_count = len(frames)
        self.images = [frame.tensor().to(self.device) for frame in frames]
        self.labels = [
            labels.read_labels(config.frame_path(seq_io.labels, k)).array
            for k in range(self.frame_count)
        ]
        self.index = {
            name: i for i, name in labels.read_label_names(seq_io.label_names).items()
        }
        quaternions = pl.Path(seq_io.img).expanduser().parent / "quaternions"
        self.planes = planes.view_planes(
            quaternions / "0.toml", planes.centroid(self.mitral_annulus(), self.grid)
        )

    def mask(self, frame: int, names: list[str]) -> np.ndarray:
        return np.isin(self.labels[frame], [self.index[name] for name in names])

    def mitral_annulus(self) -> np.ndarray:
        """The interface at ED between the LV, its blood pool and
        trabeculations, and the left atrium."""
        return planes.interface(self.mask(0, ["LV", "TB"]), self.mask(0, ["LA"]))

    def to_coords(self, points: np.ndarray) -> t.Tensor:
        """Normalized zyx coordinates of physical points."""
        index = io.physical_to_voxel(self.grid, points.reshape(-1, 3))
        return geometry.voxels_to_unit(index, self.shape).to(self.device)

    def to_points(self, coords: t.Tensor) -> np.ndarray:
        """Physical points of normalized zyx coordinates."""
        index = geometry.unit_to_voxels(coords, self.shape)
        return io.voxel_to_physical(self.grid, index.cpu().numpy())

    def plane_coords(self, plane: planes.Plane, rows, cols) -> t.Tensor:
        down, right = np.meshgrid(rows, cols, indexing="ij")
        return self.to_coords(plane.points(down, right))

    def on_plane(self, mask: np.ndarray, plane: planes.Plane, rows, cols):
        values = consistency.nearest_labels(
            t.tensor(mask, dtype=t.uint8, device=self.device),
            self.plane_coords(plane, rows, cols),
        )
        return values.cpu().numpy().reshape(len(rows), len(cols))

    def crop(self, mask: np.ndarray, plane: planes.Plane):
        """The box around the mask on the plane, None if it misses."""
        inside = self.on_plane(mask, plane, SEARCH, SEARCH)
        if not inside.any():
            return None
        return crop(inside, SEARCH, MARGIN_MM)

    def window(self, view: str) -> tuple[np.ndarray, np.ndarray]:
        """Square crop of a long-axis view over the heart in every frame."""
        boxes = [
            self.crop(self.mask(k, CHAMBERS), self.planes[view])
            for k in range(self.frame_count)
        ]
        return square(*box_union([box for box in boxes if box is not None]))
