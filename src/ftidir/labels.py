# System
import pathlib as pl
import shlex

# Third Party
import itk
import numpy as np

# Internal
from ftidir import io


def read_label_names(path: pl.Path) -> dict[int, str]:
    """Foreground labels of an ITK-SNAP label description file. Labels that
    share a name are one structure (structures); unlisted labels are not
    evaluated."""
    names = {}
    for line in pl.Path(path).expanduser().read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = shlex.split(line)
        if int(fields[0]) != 0:
            names[int(fields[0])] = fields[-1]
    return names


def read_labels(path: pl.Path) -> io.Image:
    labels = io.read_image(path)
    return labels.with_array(np.rint(labels.array).astype(np.uint8))


def warp(image: io.Image, field: io.Image, nearest: bool = False) -> io.Image:
    """Sample image at x + u(x) on the grid of an ITK displacement field (mm);
    points outside the image are 0."""
    moving = io.to_itk(image.with_array(image.array.astype(np.float32)))
    displacement = io.to_itk(field)
    interpolator = (
        itk.NearestNeighborInterpolateImageFunction
        if nearest
        else itk.LinearInterpolateImageFunction
    )
    warper = itk.WarpImageFilter[type(moving), type(moving), type(displacement)].New(
        Input=moving,
        DisplacementField=displacement,
        Interpolator=interpolator[type(moving), itk.D].New(),
    )
    warper.SetOutputParametersFromImage(displacement)
    warper.Update()
    return io.from_itk(warper.GetOutput())


def warp_labels(labels: io.Image, field: io.Image) -> io.Image:
    warped = warp(labels, field, nearest=True)
    return warped.with_array(np.rint(warped.array).astype(np.uint8))


def structures(names: dict[int, str]) -> dict[str, list[int]]:
    """Label ids of each structure: labels that share a name are merged."""
    found = {}
    for label, name in names.items():
        found.setdefault(name, []).append(label)
    return found


def dice(a: np.ndarray, b: np.ndarray, names: dict[int, str]) -> dict[str, float]:
    """Per-structure Dice and their mean; a structure absent from both is NaN."""
    scores = {}
    for name, ids in structures(names).items():
        in_a, in_b = np.isin(a, ids), np.isin(b, ids)
        total = in_a.sum() + in_b.sum()
        scores[name] = float(2 * (in_a & in_b).sum() / total) if total else np.nan
    scores["mean"] = float(np.nanmean(list(scores.values())))
    return scores


def numbered_names(*label_maps: np.ndarray) -> dict[int, str]:
    ids = np.unique(np.concatenate([np.unique(a) for a in label_maps]))
    return {int(i): str(i) for i in ids if i != 0}


def names_or_numbered(path: pl.Path | None, *label_maps: np.ndarray) -> dict[int, str]:
    """The structures of a label description file, or each label of the maps
    by its id without one."""
    if path is None:
        return numbered_names(*label_maps)
    return read_label_names(path)


def evaluate_fields(
    source: io.Image,
    target: io.Image,
    target_to_source: io.Image,
    source_to_target: io.Image,
    names: dict[int, str],
) -> tuple[dict, dict[str, io.Image]]:
    """Dice before registration and after warping each label map onto the
    other grid (the source's through the target_to_source field, on the
    target's grid, and the target's through source_to_target), each
    structure's true volume ratio (V_source / V_target) next to the median
    determinant of each field inside it (ideally the ratio for
    target_to_source, its inverse for source_to_target), and the fraction of
    labelled voxels where each field folds (determinant <= 0); and the warped
    label maps by direction."""
    warped = {
        "target_to_source": warp_labels(source, target_to_source),
        "source_to_target": warp_labels(target, source_to_target),
    }
    det_ts = jacobian_determinant(target_to_source)
    det_st = jacobian_determinant(source_to_target)
    metrics = {
        "dice_initial": dice(source.array, target.array, names),
        "dice_target_to_source": dice(
            warped["target_to_source"].array, target.array, names
        ),
        "dice_source_to_target": dice(
            warped["source_to_target"].array, source.array, names
        ),
        "volume_ratio_true": {
            name: volume_ratios(source.array, target.array, [ids])[0]
            if np.isin(source.array, ids).any() and np.isin(target.array, ids).any()
            else np.nan
            for name, ids in structures(names).items()
        },
        "jacobian_median_target_to_source": median_jacobians(
            det_ts, target.array, names
        ),
        "jacobian_median_source_to_target": median_jacobians(
            det_st, source.array, names
        ),
        "folded_fraction": {
            "target_to_source": float((det_ts[target.array > 0] <= 0).mean()),
            "source_to_target": float((det_st[source.array > 0] <= 0).mean()),
        },
    }
    return metrics, warped


def volume_ratios(
    source: np.ndarray, target: np.ndarray, groups: list[list[int]]
) -> list[float]:
    """V_source / V_target of each label group, both on one voxel grid."""
    ratios = []
    for group in groups:
        in_source, in_target = (
            np.isin(source, group).sum(),
            np.isin(target, group).sum(),
        )
        if not in_source or not in_target:
            raise ValueError(f"label group {group} is missing from a label map")
        ratios.append(float(in_source / in_target))
    return ratios


def group_map(label_map: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """1-based index of each voxel's label group; 0 outside every group."""
    groups_of = np.zeros(label_map.shape, np.uint8)
    for index, group in enumerate(groups, start=1):
        groups_of[np.isin(label_map, group)] = index
    return groups_of


def jacobian_determinant(field: io.Image) -> np.ndarray:
    """det(I + du/dx) of an ITK displacement field (xyz mm vectors), in
    float32."""
    grads = np.stack(np.gradient(field.array.astype(np.float32), axis=(2, 1, 0)), -1)
    physical_to_index = np.linalg.inv(field.direction * field.spacing)
    jac = (grads.reshape(-1, 3) @ physical_to_index.astype(np.float32)).reshape(
        grads.shape
    )
    for i in range(3):
        jac[..., i, i] += 1
    return det3(jac)


def det3(m: np.ndarray) -> np.ndarray:
    """Determinants of stacked 3x3 matrices by cofactor expansion."""
    return (
        m[..., 0, 0] * (m[..., 1, 1] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 1])
        - m[..., 0, 1] * (m[..., 1, 0] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 0])
        + m[..., 0, 2] * (m[..., 1, 0] * m[..., 2, 1] - m[..., 1, 1] * m[..., 2, 0])
    )


def median_jacobians(
    determinant: np.ndarray, label_map: np.ndarray, names: dict[int, str]
) -> dict[str, float]:
    """Median determinant within each structure; NaN for absent structures."""
    inside = {name: np.isin(label_map, ids) for name, ids in structures(names).items()}
    return {
        name: float(np.median(determinant[mask])) if mask.any() else np.nan
        for name, mask in inside.items()
    }


def surface(mask: np.ndarray) -> np.ndarray:
    """Voxels of a 3D mask with a 6-neighbour outside it (or outside the array)."""
    padded = np.pad(mask, 1)
    interior = mask.copy()
    for axis in range(3):
        for shift in [-1, 1]:
            interior &= np.roll(padded, shift, axis)[1:-1, 1:-1, 1:-1]
    return mask & ~interior


def boundary_distance(mask: np.ndarray, spacing_zyx: np.ndarray) -> np.ndarray:
    """Signed distance in mm from every voxel to the boundary of a 3D mask,
    negative inside."""
    image = itk.image_from_array(mask.astype(np.uint8))
    image.SetSpacing(spacing_zyx[::-1].tolist())
    distance = itk.signed_maurer_distance_map_image_filter(
        image, use_image_spacing=True, squared_distance=False, inside_is_positive=False
    )
    return itk.array_from_image(distance)


def distance_to_surface(mask: np.ndarray, spacing_zyx: np.ndarray) -> np.ndarray:
    """Distance in mm from every voxel to the boundary of a 3D mask."""
    return np.abs(boundary_distance(mask, spacing_zyx))


def signed_distance(
    mask: np.ndarray, spacing_zyx: np.ndarray, clip_mm: float
) -> np.ndarray:
    """Normalized signed distance to the boundary of a 3D mask (Temporal-IDIR):
    negative inside, divided by the deepest point's distance; positive outside,
    capped at clip_mm and divided by it."""
    if not mask.any():
        raise ValueError("signed distance of an empty mask")
    distance = boundary_distance(mask, spacing_zyx).astype(np.float32)
    inside = distance < 0
    distance[~inside] = np.minimum(distance[~inside], clip_mm) / clip_mm
    if inside.any():
        distance[inside] /= -distance[inside].min()
    return distance


def distance_channels(
    label_map: np.ndarray,
    spacing_zyx: np.ndarray,
    groups: list[list[int]] | None,
    clip_mm: float,
) -> np.ndarray:
    """signed_distance of each label group, stacked (groups, z, y, x); one
    channel of every nonzero label if groups is None."""
    masks = (
        [label_map > 0]
        if groups is None
        else [np.isin(label_map, group) for group in groups]
    )
    return np.stack([signed_distance(mask, spacing_zyx, clip_mm) for mask in masks])


def surface_distances(
    a: np.ndarray, b: np.ndarray, spacing_zyx: np.ndarray
) -> np.ndarray | None:
    """Distances in mm from each surface voxel of a to the surface of b and from
    each of b to a, within their bounding box; None if either is empty."""
    if not a.any() or not b.any():
        return None
    occupied = np.argwhere(a | b)
    low = np.maximum(occupied.min(0) - 1, 0)
    high = occupied.max(0) + 2
    box = tuple(slice(lo, hi) for lo, hi in zip(low, high, strict=True))
    a, b = a[box], b[box]
    return np.concatenate(
        [
            distance_to_surface(b, spacing_zyx)[surface(a)],
            distance_to_surface(a, spacing_zyx)[surface(b)],
        ]
    )


def surface_metrics(
    a: np.ndarray, b: np.ndarray, spacing_zyx: np.ndarray, names: dict[int, str]
) -> dict[str, dict[str, float]]:
    """Per-structure 95th-percentile Hausdorff distance (hd95) and average
    symmetric surface distance (assd) in mm with their means over structures;
    NaN where a structure is missing from either label map."""
    metrics = {"hd95": {}, "assd": {}}
    for name, ids in structures(names).items():
        distances = surface_distances(np.isin(a, ids), np.isin(b, ids), spacing_zyx)
        metrics["hd95"][name] = (
            np.nan if distances is None else float(np.percentile(distances, 95))
        )
        metrics["assd"][name] = np.nan if distances is None else float(distances.mean())
    for scores in metrics.values():
        scores["mean"] = float(np.nanmean(list(scores.values())))
    return metrics
