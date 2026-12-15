# System
import pathlib as pl

# Third Party
import numpy as np
import torch as t
import tqdm

# Internal
from ftidir import config, geometry, io, model

# The image each direction of a pair moves points from, and the one it moves
# them into
ROLES = {
    "target_to_source": ("target", "source"),
    "source_to_target": ("source", "target"),
}
DIRECTIONS = list(ROLES)


def compute_landmarks(network, landmarks, image_size):
    """Landmarks (zyx voxels) moved by network alone."""
    device = next(network.parameters()).device
    points = geometry.voxels_to_unit(landmarks, image_size)
    output = network(points.to(device))
    return (
        landmarks
        + geometry.coorddiffs_to_voxels(output, image_size).detach().cpu().numpy()
    )


def _in_halves(fn, points, max_batch):
    """fn(points), a tuple of per-point tensors, evaluated on halves of points,
    recursively, until no part exceeds max_batch points."""
    if points.shape[0] <= max_batch:
        return fn(points)
    halves = t.split(points, (points.shape[0] + 1) // 2)
    parts = [_in_halves(fn, half, max_batch) for half in halves]
    return tuple(t.cat(outputs, dim=0) for outputs in zip(*parts, strict=True))


def _jacobian(points, values):
    return geometry.compute_jacobian_matrix(points, values, add_identity=False)


def _times_transpose(rows, matrices):
    """Each row r_i times matrices_i transposed, i.e. (matrices_i r_i)^T."""
    return t.bmm(rows.unsqueeze(1), matrices.transpose(-2, -1)).squeeze(1)


def _cycle_estimate(forward, backward, points, order):
    """See cycle_estimate, on one batch."""
    mapped = points + forward(points)
    round_trip = mapped + backward(mapped)
    residual = points - round_trip
    # Newton step from mapped towards the point that backward sends to points
    step = _times_transpose(residual, t.linalg.inv(_jacobian(mapped, round_trip)))
    offset = step.detach()
    if order > 1:
        curvature = _jacobian(mapped, mapped + step)
        offset = offset + 0.5 * _times_transpose(residual, curvature).detach()
    # Detached so that a large slice does not keep every batch's graph alive
    return mapped.detach(), offset


def cycle_estimate(forward, backward, points, order=2, max_batch=10000):
    """Points mapped by forward, and the offset from there to the Taylor
    estimate (order 1 or 2) of where the inverse of backward maps them; ccIDIR's
    cycle inference takes the midpoint, mapped + offset / 2. Evaluated in
    batches of at most max_batch points."""
    return _in_halves(
        lambda part: _cycle_estimate(forward, backward, part, order),
        points,
        max_batch,
    )


def propagate_landmarks_cycle(
    forward, backward, landmarks, image_size, inf_order=2, max_batch=10000
):
    """Landmarks (zyx voxels) moved by cycle inference, and the difference
    between forward's map and the inverse estimate of backward (voxels)."""
    device = next(forward.parameters()).device
    points = geometry.voxels_to_unit(landmarks, image_size).to(device)
    mapped, offset = cycle_estimate(forward, backward, points, inf_order, max_batch)

    def to_voxels(coords):
        return geometry.unit_to_voxels(coords, image_size).detach().cpu().numpy()

    midpoint = to_voxels(mapped + 0.5 * offset)
    return midpoint, to_voxels(mapped) - to_voxels(mapped + offset)


def cycle_displacement(forward, backward, points, order, max_batch=10000):
    """Displacement of points by ccIDIR's cycle inference, halfway from
    forward's map towards the Taylor inverse of backward (cycle_estimate), and
    the offset between the two; gradients are enabled for the inverse."""
    with t.enable_grad():
        start = points.detach().requires_grad_(True)
        mapped, offset = cycle_estimate(forward, backward, start, order, max_batch)
    return mapped + 0.5 * offset - points.detach(), offset


def load_network(net: config.NetworkConfig, path: pl.Path, device):
    """The network saved at path: a pair run's network, or with a time
    encoding a sequence run's, as a field (model.make_field) whose base is
    the network."""
    field = model.make_field(net, 0, 0)
    field.load_state_dict(t.load(path, map_location=device))
    return field.to(device).eval()


def pair_networks(
    cfg: config.PairExperiment, networks_dir: pl.Path, device
) -> dict[str, t.nn.Module]:
    """The networks of both directions of a pair (DIRECTIONS) saved in
    networks_dir: a pair run's two, or with a time encoding a sequence run's
    network at the times of the pair's frames."""
    net = cfg.registration.network
    if net.time_encoding != "periodic":
        return {
            direction: load_network(
                net, networks_dir / model.pair_network_name(direction), device
            )
            for direction in DIRECTIONS
        }
    path = networks_dir / model.SEQUENCE_NETWORK
    base = load_network(net, path, device).base
    source, target = cfg.io.img_source_frame, cfg.io.img_target_frame
    return {
        "target_to_source": model.make_field(net, target, source, base),
        "source_to_target": model.make_field(net, source, target, base),
    }


def _sample_volume(volume, points, shape):
    """volume (1 x 1 x D x H x W) sampled trilinearly at zyx points in [-1, 1],
    reshaped to shape."""
    grid = t.flip(points[None, None, None, :], [-1])
    return t.nn.functional.grid_sample(volume, grid, align_corners=True).reshape(shape)


def slice_displacement(network, other, points, inside, order, max_batch):
    """Displacement by network at points[inside], zero elsewhere, and the
    cycle uncertainty: with order > 0, cycle inference with the Taylor
    inverse of other (cycle_displacement); with order 0, network alone and no
    uncertainty."""
    displacement = t.zeros_like(points)
    uncertainty = t.zeros_like(points)
    selected = points[inside]
    if selected.shape[0] == 0:
        return displacement, uncertainty
    if order > 0:
        displacement[inside], uncertainty[inside] = cycle_displacement(
            network, other, selected, order, max_batch
        )
    else:
        displacement[inside] = network(selected)
    return displacement, uncertainty


@t.no_grad()
def slice_fields(
    networks: dict,
    images: dict,
    masks: dict,
    shape,
    loc=0.1,
    order=2,
    max_batch=10000,
    mask_outputs=True,
):
    """On the slice at loc along the first axis, of the given 2D shape, as
    arrays by direction (ROLES): the displacement, its cycle uncertainty, and
    the image the direction moves points into, warped by it. networks are by
    direction, images and masks (tensors 1 x 1 x D x H x W) by role (source,
    target). With mask_outputs, each direction is zero outside the mask of
    the image it moves points from."""
    device = images["target"].device
    rows, cols = t.meshgrid(
        t.linspace(-1, 1, shape[0]), t.linspace(-1, 1, shape[1]), indexing="ij"
    )
    grid = t.stack((t.zeros_like(rows) + loc, rows, cols), axis=-1)
    points = grid.to(device).flatten(0, -2)

    fields, uncertainties, warped = {}, {}, {}
    for direction, (start, end) in ROLES.items():
        opposite = f"{end}_to_{start}"
        in_mask = _sample_volume(masks[start], points, shape) > 0
        inside = in_mask.flatten() | (not mask_outputs)
        displacement, uncertainty = slice_displacement(
            networks[direction], networks[opposite], points, inside, order, max_batch
        )
        image = _sample_volume(images[end][None, None], points + displacement, shape)
        if mask_outputs:
            image *= 1 * in_mask
        fields[direction] = displacement.reshape(*shape, 3).cpu().numpy()
        uncertainties[direction] = uncertainty.reshape(*shape, 3).cpu().numpy()
        warped[direction] = image.reshape(*shape).cpu().numpy()
    return fields, uncertainties, warped


def full_volumes(
    networks: dict,
    inf: config.InferenceConfig,
    source: io.Image,
    target: io.Image,
    masks: dict[str, io.Image],
    device,
) -> dict[str, io.Image]:
    """Both directions' displacement fields (ITK convention, mm), warped images
    and, in cycle mode, uncertainty magnitudes (mm), each on the grid of the
    image the direction moves points from, keyed by their file names without
    extension. masks are the pair's (mask_source, mask_target; everywhere
    without one)."""
    print("Generating full fields, images and uncertainties slice by slice")
    shape = target.array.shape
    grids = {"source": source, "target": target}
    images = {role: grid.tensor().to(device) for role, grid in grids.items()}
    mask_volumes = {
        role: t.as_tensor(
            masks[f"mask_{role}"].array
            if f"mask_{role}" in masks
            else np.ones(grid.array.shape),
            dtype=t.float32,
            device=device,
        )[None, None]
        for role, grid in grids.items()
    }
    slices = {name: {d: [] for d in ROLES} for name in ["field", "unc", "warped"]}
    for slicenum in tqdm.tqdm(range(shape[0])):
        sliceloc = (slicenum / (shape[0] - 1)) * 2 - 1
        values = slice_fields(
            networks,
            images,
            mask_volumes,
            list(shape[1:]),
            sliceloc,
            inf.field_order,
            inf.batch_size,
            inf.mask_outputs,
        )
        for name, by_direction in zip(slices, values, strict=True):
            for direction, value in by_direction.items():
                slices[name][direction].append(value)

    to_voxels = geometry.voxels_per_unit(shape).numpy()
    volumes = {}
    for direction, (start, _) in ROLES.items():
        grid = grids[start]
        stacked = {name: np.stack(slices[name][direction]) for name in slices}
        volumes[f"field_{direction}"] = io.displacement_field(
            grid, stacked["field"] * to_voxels
        )
        if inf.mode == "cycle":
            uncertainty = io.displacement_field(grid, stacked["unc"] * to_voxels)
            volumes[f"uncertainty_mm_{direction}"] = grid.with_array(
                np.linalg.norm(uncertainty.array, axis=-1)
            )
        volumes[f"warped_{direction}"] = grid.with_array(
            stacked["warped"].astype(np.float32)
        )
    return volumes
