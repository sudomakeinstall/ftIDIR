# System
import dataclasses
import pathlib as pl

# Third Party
import itk
import numpy as np
import torch as t

# Arrays are indexed zyx (numpy/ITK array order). Geometry is stored as ITK
# defines it: spacing and origin in xyz, direction maps index xyz to LPS mm.


@dataclasses.dataclass(frozen=True)
class Image:
    array: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    direction: np.ndarray

    @property
    def voxel_size_zyx(self) -> np.ndarray:
        return self.spacing[::-1].copy()

    def with_array(self, array: np.ndarray) -> "Image":
        return dataclasses.replace(self, array=array)

    def tensor(self) -> t.Tensor:
        return t.tensor(self.array, dtype=t.float32)


def clip_intensity(image: Image, window: tuple[float, float] | None) -> Image:
    """The image with intensities clipped to window, or unchanged without one."""
    if window is None:
        return image
    return image.with_array(np.clip(image.array, *window))


def read_image_pair(
    path_a: pl.Path, frame_a: int | None, path_b: pl.Path, frame_b: int | None
) -> tuple[Image, Image]:
    """Two images, reading a shared 4D file once."""
    if path_a == path_b and frame_a is not None and frame_b is not None:
        return tuple(read_frames(path_a, [frame_a, frame_b]))
    return read_image(path_a, frame_a), read_image(path_b, frame_b)


def read_image(path: pl.Path, frame: int | None = None) -> Image:
    """Read a 3D image, or one frame of a 4D (xyzt) image."""
    image = from_itk(itk.imread(str(pl.Path(path).expanduser()), itk.F))
    if image.array.ndim == 4:
        if frame is None:
            raise ValueError(f"{path} is 4D; a frame index is required")
        return select_frame(image, frame)
    if frame is not None:
        raise ValueError(f"{path} is {image.array.ndim}D; frame {frame} is invalid")
    return image


def read_frames(path: pl.Path, frames: list[int] | None = None) -> list[Image]:
    """Frames of a 4D image, all of them by default."""
    image = from_itk(itk.imread(str(pl.Path(path).expanduser()), itk.F))
    if image.array.ndim != 4:
        raise ValueError(f"{path} is {image.array.ndim}D; a 4D image is required")
    frames = range(image.array.shape[0]) if frames is None else frames
    return [select_frame(image, frame) for frame in frames]


def frame_count(path: pl.Path) -> int:
    """Frame count of a 4D image, read from its header."""
    reader = itk.ImageFileReader[itk.Image[itk.F, 4]].New(
        FileName=str(pl.Path(path).expanduser())
    )
    reader.UpdateOutputInformation()
    return int(reader.GetOutput().GetLargestPossibleRegion().GetSize()[3])


def select_frame(image: Image, frame: int) -> Image:
    """Frame of a 4D image (array tzyx) with the spatial part of its geometry."""
    frames = image.array.shape[0]
    if not 0 <= frame < frames:
        raise ValueError(f"frame {frame} is out of range for {frames} frames")
    time_coupling = np.concatenate([image.direction[3, :3], image.direction[:3, 3]])
    if np.any(time_coupling != 0):
        raise ValueError("4D direction mixes the time axis with spatial axes")
    return Image(
        array=image.array[frame].copy(),
        spacing=image.spacing[:3].copy(),
        origin=image.origin[:3].copy(),
        direction=image.direction[:3, :3].copy(),
    )


def read_displacement_field(path: pl.Path) -> Image:
    """Read an xyz vector field (mm) as an Image with a trailing vector axis."""
    return from_itk(itk.imread(str(path), itk.Vector[itk.F, 3]))


def from_itk(image) -> Image:
    return Image(
        array=itk.array_from_image(image),
        spacing=np.array(itk.spacing(image), dtype=float),
        origin=np.array(itk.origin(image), dtype=float),
        direction=itk.array_from_matrix(image.GetDirection()).astype(float),
    )


def read_mask(
    path: pl.Path, labels: list[int] | None = None, dilation_mm: float = 0
) -> Image:
    """Binary mask of the nonzero voxels, or of the given label ids, optionally
    dilated by a physical distance."""
    image = read_image(path)
    keep = image.array > 0 if labels is None else np.isin(np.rint(image.array), labels)
    mask = image.with_array(keep.astype(np.uint8))
    return dilate(mask, dilation_mm) if dilation_mm > 0 else mask


def dilate(mask: Image, distance_mm: float) -> Image:
    """Voxels whose centre lies within distance_mm of a mask voxel centre."""
    distance = itk.signed_maurer_distance_map_image_filter(
        to_itk(mask), use_image_spacing=True, squared_distance=False
    )
    return mask.with_array(
        (itk.array_from_image(distance) <= distance_mm).astype(np.uint8)
    )


def to_itk(image: Image):
    """itk image; a trailing axis of length 3 becomes a float32 vector image."""
    array = np.ascontiguousarray(image.array)
    if array.ndim == 4 and array.shape[-1] == 3:
        itk_image = itk.image_from_array(
            array.astype(np.float32), ttype=itk.Image[itk.Vector[itk.F, 3], 3]
        )
    else:
        itk_image = itk.image_from_array(array)
    itk_image.SetSpacing(image.spacing.tolist())
    itk_image.SetOrigin(image.origin.tolist())
    itk_image.SetDirection(itk.matrix_from_array(image.direction))
    return itk_image


def write_image(image: Image, path: pl.Path):
    itk.imwrite(to_itk(image), str(path), compression=True)


def same_grid(a: Image, b: Image, atol: float = 1e-4) -> bool:
    return (
        a.array.shape == b.array.shape
        and np.allclose(a.spacing, b.spacing, atol=atol)
        and np.allclose(a.origin, b.origin, atol=atol)
        and np.allclose(a.direction, b.direction, atol=atol)
    )


def require_same_grid(**images: Image):
    """Registration happens in a shared normalized index space, so all inputs
    must live on one voxel grid; resample upstream otherwise."""
    (first_name, first), *rest = images.items()
    for name, image in rest:
        if not same_grid(first, image):
            raise ValueError(
                f"{name} is not on the same voxel grid as {first_name}: "
                f"shape {image.array.shape} vs {first.array.shape}, "
                f"spacing {image.spacing} vs {first.spacing}, "
                f"origin {image.origin} vs {first.origin}"
            )


def voxel_to_physical(image: Image, voxels_zyx: np.ndarray) -> np.ndarray:
    """Continuous zyx voxel indices to xyz physical (LPS mm) points."""
    index_xyz = np.asarray(voxels_zyx, dtype=float)[..., ::-1]
    return image.origin + (index_xyz * image.spacing) @ image.direction.T


def physical_to_voxel(image: Image, points_xyz: np.ndarray) -> np.ndarray:
    """xyz physical (LPS mm) points to continuous zyx voxel indices."""
    offset = np.asarray(points_xyz, dtype=float) - image.origin
    index_xyz = offset @ np.linalg.inv(image.direction).T / image.spacing
    return index_xyz[..., ::-1]


def voxel_displacement_to_physical(
    image: Image, displacement_zyx: np.ndarray
) -> np.ndarray:
    """zyx voxel displacement vectors to xyz physical (mm) displacement vectors."""
    index_xyz = np.asarray(displacement_zyx, dtype=float)[..., ::-1]
    return (index_xyz * image.spacing) @ image.direction.T


def displacement_field(grid: Image, displacement_zyx: np.ndarray) -> Image:
    """zyx voxel displacements sampled on grid as an ITK displacement field (xyz
    vectors in mm), in float32 throughout so full volumes stay affordable."""
    index_to_physical = (grid.direction * grid.spacing).astype(np.float32)
    index_xyz = displacement_zyx.astype(np.float32, copy=False)[..., ::-1]
    return grid.with_array(index_xyz @ index_to_physical.T)


def read_landmarks(
    path: pl.Path, image: Image | None = None, physical: bool = False
) -> np.ndarray:
    """Read landmarks as zyx voxel indices from a csv of zyx voxels or, with
    physical=True, of xyz LPS mm points in image's space."""
    landmarks = np.loadtxt(pl.Path(path).expanduser(), delimiter=",", ndmin=2)
    if physical:
        if image is None:
            raise ValueError("physical landmarks need an image for their geometry")
        return physical_to_voxel(image, landmarks)
    return landmarks


def write_landmarks(path: pl.Path, landmarks: np.ndarray):
    np.savetxt(path, landmarks, delimiter=",", fmt="%.3f")
