# System
import pathlib as pl
from collections.abc import Callable

# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import config, geometry, inference, labels, model

Displacement = Callable[[t.Tensor], t.Tensor]


def composed(first: Displacement, second: Displacement, coords: t.Tensor):
    """Displacement of first followed by second."""
    step = first(coords)
    return step + second(coords + step)


def inverse_error(forward: Displacement, backward: Displacement, coords: t.Tensor):
    """Residual of a round trip; zero for exact inverses."""
    return composed(forward, backward, coords)


def transitivity_error(
    direct: Displacement,
    first: Displacement,
    second: Displacement,
    coords: t.Tensor,
):
    """Direct displacement minus the one composed through an intermediate frame."""
    return direct(coords) - composed(first, second, coords)


def error_stats(errors: t.Tensor, shape, voxel_size: t.Tensor) -> dict:
    """Mean and 95th percentile magnitude in mm of normalized coordinate
    differences on a zyx grid of the given shape and voxel size."""
    mm = geometry.coorddiffs_to_voxels(errors, shape) * voxel_size.to(errors.device)
    norms = t.linalg.vector_norm(mm, dim=1)
    return {"mean_mm": float(norms.mean()), "p95_mm": float(t.quantile(norms, 0.95))}


def sample_points(mask, count: int, seed: int, device) -> t.Tensor:
    """Up to count normalized coordinates of the mask's nonzero voxels."""
    coords = geometry.make_masked_coordinate_tensor(mask, device)
    generator = t.Generator().manual_seed(seed)
    keep = t.randperm(coords.shape[0], generator=generator)[:count]
    return coords[keep.to(device)]


def sequence_displacements(
    net: config.NetworkConfig, network_file: pl.Path, device
) -> Callable[[int, int], Displacement]:
    """Displacement between any two frames from a sequence run's network."""
    base = inference.load_network(net, network_file, device).base

    def displacement(at: int, to: int) -> Displacement:
        return model.make_field(net, at, to, base)

    return displacement


def pair_network_file(method_dir: pl.Path, at: int, to: int) -> pl.Path:
    """Network of at -> to in a pairwise method: pair_<s>_<t> holds t -> s
    (target_to_source) and s -> t (source_to_target)."""
    for run_name, direction in [
        (f"pair_{at}_{to}", "source_to_target"),
        (f"pair_{to}_{at}", "target_to_source"),
    ]:
        path = method_dir / run_name / model.pair_network_name(direction)
        if path.exists():
            return path
    raise FileNotFoundError(f"no pair run of frames {at} and {to} in {method_dir}")


def pairwise_displacements(
    method_dir: pl.Path, device
) -> Callable[[int, int], Displacement]:
    """Displacement between frames with a pair run in method_dir."""
    loaded = {}

    def displacement(at: int, to: int) -> Displacement:
        if (at, to) not in loaded:
            path = pair_network_file(method_dir, at, to)
            cfg = config.load_config(
                config.PairExperiment, path.parent / "config.resolved.toml"
            )
            loaded[(at, to)] = inference.load_network(
                cfg.registration.network, path, device
            )
        return loaded[(at, to)]

    return displacement


def taylor_displacements(
    displacement: Callable[[int, int], Displacement], order: int, max_batch=10000
) -> Callable[[int, int], Displacement]:
    """Cycle inference of order (1 or 2) from displacement both ways, as
    registration infers fields and landmarks: the network of a -> b moves
    points halfway towards the Taylor inverse of b -> a."""

    def pair(at: int, to: int) -> Displacement:
        forward, backward = displacement(at, to), displacement(to, at)

        def moved(coords: t.Tensor) -> t.Tensor:
            return inference.cycle_displacement(
                forward, backward, coords, order, max_batch
            )[0]

        return moved

    return pair


def reference_paths(
    reference_frames: list[int], frame_count: int
) -> list[tuple[int, int, int]]:
    """Paths (a, b, c) from each reference frame a through every other
    reference frame b to each non-reference frame c."""
    return [
        (a, b, c)
        for a in reference_frames
        for b in reference_frames
        if b != a
        for c in range(frame_count)
        if c not in reference_frames
    ]


@t.no_grad()
def evaluate(
    displacement: Callable[[int, int], Displacement],
    points: dict[int, t.Tensor],
    reference_frames: list[int],
    frame_count: int,
    shape,
    voxel_size: t.Tensor,
    pairs: list[tuple[int, int]] | None = None,
) -> dict:
    """Inverse-consistency error of both directions of each evaluated pair (by
    default every reference pair) and transitivity error of each reference
    path whose three pairs are evaluated; points are sampled per frame."""
    if pairs is None:
        pairs = config.reference_pairs(reference_frames, frame_count)
    joined = {frozenset(pair) for pair in pairs}
    inverse = []
    for source, target in pairs:
        for at, to in [(source, target), (target, source)]:
            errors = inverse_error(
                displacement(at, to), displacement(to, at), points[at]
            )
            inverse.append(
                {"at": at, "to": to, **error_stats(errors, shape, voxel_size)}
            )
    transitivity = []
    for a, b, c in reference_paths(reference_frames, frame_count):
        if not {frozenset((a, b)), frozenset((a, c)), frozenset((b, c))} <= joined:
            continue
        errors = transitivity_error(
            displacement(a, c), displacement(a, b), displacement(b, c), points[a]
        )
        transitivity.append(
            {"path": [a, b, c], **error_stats(errors, shape, voxel_size)}
        )
    return {"inverse": inverse, "transitivity": transitivity}


def correlation(a: t.Tensor, b: t.Tensor) -> float:
    """Normalized cross-correlation of two sample vectors."""
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / (a.square().mean() * b.square().mean()).sqrt())


@t.no_grad()
def similarity(
    displacement: Callable[[int, int], Displacement],
    images: list[t.Tensor],
    points: dict[int, t.Tensor],
    reference_frames: list[int],
    pairs: list[tuple[int, int]] | None = None,
) -> list[dict]:
    """NCC between frame at, sampled at its points, and frame to, sampled where
    the registration moves them, for both directions of each evaluated pair (by
    default every reference pair); ncc_initial is the NCC before
    registration."""
    if pairs is None:
        pairs = config.reference_pairs(reference_frames, len(images))
    results = []
    for source, target in pairs:
        for at, to in [(source, target), (target, source)]:
            coords = points[at]
            fixed = geometry.sample(images[at], coords)
            moved = coords + displacement(at, to)(coords)
            results.append(
                {
                    "at": at,
                    "to": to,
                    "ncc": correlation(fixed, geometry.sample(images[to], moved)),
                    "ncc_initial": correlation(
                        fixed, geometry.sample(images[to], coords)
                    ),
                }
            )
    return results


@t.no_grad()
def drift(
    displacement: Callable[[int, int], Displacement],
    coords: t.Tensor,
    start: int,
    frame_count: int,
    shape,
    voxel_size: t.Tensor,
    direct_frames: set[int] | None = None,
) -> list[dict]:
    """Track points of frame start through each consecutive frame once around
    the cycle. After each step reaching a frame of direct_frames (by default
    every frame), the error is the tracked position minus the direct
    registration from start to that frame; at the last step, back at start,
    it is the closure error of the whole loop."""
    return [
        {
            "step": step,
            "frame": frame,
            **error_stats(tracked - direct, shape, voxel_size),
        }
        for step, frame, tracked, direct in tracked_positions(
            displacement, coords, start, frame_count, direct_frames=direct_frames
        )
        if direct is not None
    ]


def tracked_positions(
    displacement: Callable[[int, int], Displacement],
    coords: t.Tensor,
    start: int,
    frame_count: int,
    direction: int = 1,
    direct_frames: set[int] | None = None,
):
    """(step, frame, tracked, direct) after each step of tracking points of
    frame start through each consecutive frame once around the cycle, forward
    (direction 1) or in reverse (-1): the tracked positions and the direct
    registration from start to that frame (the points themselves, back at
    start; None for a frame outside direct_frames, by default every frame)."""
    position = coords
    for step in range(1, frame_count + 1):
        at = (start + direction * (step - 1)) % frame_count
        to = (start + direction * step) % frame_count
        position = position + displacement(at, to)(position)
        if to == start:
            direct = coords
        elif direct_frames is None or to in direct_frames:
            direct = coords + displacement(start, to)(coords)
        else:
            direct = None
        yield step, to, position, direct


def pulled_back(
    displacement: Callable[[int, int], Displacement],
    coords: t.Tensor,
    end: int,
    start: int,
    frame_count: int,
    direction: int,
) -> t.Tensor:
    """Points of frame end followed through each consecutive frame in
    direction (1 or -1) until they reach frame start."""
    for _, frame, position, _ in tracked_positions(
        displacement, coords, end, frame_count, direction, set()
    ):
        if frame == start:
            return position
    raise ValueError(f"frame {start} is not on the cycle of {frame_count} frames")


def nearest_labels(label_map: t.Tensor, coords: t.Tensor) -> t.Tensor:
    """Labels at the nearest voxel of normalized zyx coordinates; 0 outside."""
    size = t.tensor(label_map.shape, device=coords.device)
    index = t.round((coords + 1) * (size - 1) / 2).long()
    inside = ((index >= 0) & (index < size)).all(1)
    values = t.zeros(len(coords), dtype=label_map.dtype, device=coords.device)
    i = index[inside]
    values[inside] = label_map[i[:, 0], i[:, 1], i[:, 2]]
    return values


def label_routes(
    displacement: Callable[[int, int], Displacement],
    start: int,
    end: int,
    frame_count: int,
) -> dict[str, Callable[[t.Tensor], t.Tensor]]:
    """Each route's map from points of frame end to their positions in frame
    start: directly, back through each consecutive frame (forward from start)
    and around the other way (reverse)."""
    return {
        "direct": lambda c: c + displacement(end, start)(c),
        "forward": lambda c: pulled_back(displacement, c, end, start, frame_count, -1),
        "reverse": lambda c: pulled_back(displacement, c, end, start, frame_count, 1),
    }


@t.no_grad()
def carried_labels(
    displacement: Callable[[int, int], Displacement],
    start_labels: t.Tensor,
    start: int,
    end: int,
    frame_count: int,
    chunk: int = 2**18,
) -> dict[str, np.ndarray]:
    """The labels of frame start carried by each route of label_routes onto
    every voxel of frame end, pulled back as in label_tracking."""
    shape = start_labels.shape
    coords = geometry.make_masked_coordinate_tensor(t.ones(shape), start_labels.device)
    return {
        route: t.cat(
            [nearest_labels(start_labels, follow(part)) for part in coords.split(chunk)]
        )
        .reshape(shape)
        .cpu()
        .numpy()
        for route, follow in label_routes(displacement, start, end, frame_count).items()
    }


@t.no_grad()
def label_tracking(
    displacement: Callable[[int, int], Displacement],
    start_labels: t.Tensor,
    end_labels: t.Tensor,
    region: t.Tensor,
    start: int,
    end: int,
    frame_count: int,
    names: dict[int, str],
    chunk: int = 2**18,
) -> dict:
    """Dice of the labels of frame start carried to frame end directly, through
    each consecutive frame forward (start, start + 1, ..., end) and in reverse
    (start, start - 1, ..., end), on the voxels of region in frame end. Labels
    are pulled back: each voxel of end follows the route backwards to start
    and takes the label nearest it there. Labels carried outside region are
    not counted."""
    coords = geometry.make_masked_coordinate_tensor(region, start_labels.device)
    followed = label_routes(displacement, start, end, frame_count)
    carried = {route: [] for route in followed}
    target = []
    for part in coords.split(chunk):
        target.append(nearest_labels(end_labels, part))
        for route, follow in followed.items():
            carried[route].append(nearest_labels(start_labels, follow(part)))
    target = t.cat(target).cpu().numpy()
    return {
        "initial": labels.dice(
            nearest_labels(start_labels, coords).cpu().numpy(), target, names
        )
    } | {
        route: labels.dice(t.cat(found).cpu().numpy(), target, names)
        for route, found in carried.items()
    }
