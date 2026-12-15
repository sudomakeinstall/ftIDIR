# Third Party
import numpy as np
import torch as t


def gradient(input_coords, output):
    """Compute the gradient of the output wrt the input."""
    grad_outputs = t.ones_like(output)
    grad = t.autograd.grad(
        output, [input_coords], grad_outputs=grad_outputs, create_graph=True
    )[0]
    return grad


def compute_jacobian_matrix(input_coords, output, add_identity=True):
    """Compute the Jacobian matrix of the output wrt the input."""
    jacobian_matrix = t.zeros(input_coords.shape[0], 3, 3, device=input_coords.device)
    for i in range(3):
        jacobian_matrix[:, i, :] = gradient(input_coords, output[:, i])
        if add_identity:
            jacobian_matrix[:, i, i] += t.ones_like(jacobian_matrix[:, i, i])
    return jacobian_matrix


def voxels_per_unit(image_size, device="cpu"):
    """Voxels per normalized unit along each axis; [-1, 1] spans voxel 0 to s-1."""
    return t.tensor([0.5 * (s - 1) for s in image_size], dtype=t.float32, device=device)


def voxels_to_unit(landmarks, image_size):
    """zyx voxel indices to normalized [-1, 1] coordinates."""
    landmarks = t.as_tensor(np.ascontiguousarray(landmarks), dtype=t.float32)
    return landmarks / voxels_per_unit(image_size) - 1.0


def unit_to_voxels(coords, image_size):
    """Normalized [-1, 1] coordinates to zyx voxel indices."""
    return (coords + 1.0) * voxels_per_unit(image_size, coords.device)


def coorddiffs_to_voxels(coorddiffs, image_size):
    """Normalized coordinate differences to zyx voxel differences."""
    return coorddiffs * voxels_per_unit(image_size, coorddiffs.device)


def _trilinear(lookup, shape, points):
    """Trilinear interpolation at normalized zyx points of a volume of shape,
    read through lookup(i, j, k) at integer voxel indices."""
    x_indices = (points[:, 0] + 1) * (shape[0] - 1) * 0.5
    y_indices = (points[:, 1] + 1) * (shape[1] - 1) * 0.5
    z_indices = (points[:, 2] + 1) * (shape[2] - 1) * 0.5

    x0 = t.floor(x_indices.detach()).to(t.long)
    y0 = t.floor(y_indices.detach()).to(t.long)
    z0 = t.floor(z_indices.detach()).to(t.long)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    x0 = t.clamp(x0, 0, shape[0] - 1)
    y0 = t.clamp(y0, 0, shape[1] - 1)
    z0 = t.clamp(z0, 0, shape[2] - 1)
    x1 = t.clamp(x1, 0, shape[0] - 1)
    y1 = t.clamp(y1, 0, shape[1] - 1)
    z1 = t.clamp(z1, 0, shape[2] - 1)

    x = x_indices - x0
    y = y_indices - y0
    z = z_indices - z0

    return (
        lookup(x0, y0, z0) * (1 - x) * (1 - y) * (1 - z)
        + lookup(x1, y0, z0) * x * (1 - y) * (1 - z)
        + lookup(x0, y1, z0) * (1 - x) * y * (1 - z)
        + lookup(x0, y0, z1) * (1 - x) * (1 - y) * z
        + lookup(x1, y0, z1) * x * (1 - y) * z
        + lookup(x0, y1, z1) * (1 - x) * y * z
        + lookup(x1, y1, z0) * x * y * (1 - z)
        + lookup(x1, y1, z1) * x * y * z
    )


def sample(volume, points):
    """volume sampled trilinearly at normalized zyx points (N x 3)."""
    return _trilinear(lambda i, j, k: volume[i, j, k], volume.shape, points)


def sample_frames(stack, frames, points):
    """Each point sampled in its own frame of stack (frames by volume); equals
    sample on that frame exactly, in one pass over all frames."""
    return _trilinear(lambda i, j, k: stack[frames, i, j, k], stack.shape[1:], points)


def sample_indices(available: int, count: int, device) -> t.Tensor:
    """count random indices below available, drawn with replacement: cheap
    however many are available, unlike a permutation of them all. Every index
    once, shuffled, when count covers them all."""
    if count >= available:
        return t.randperm(available, device=device)
    return t.randint(available, (count,), device=device)


def make_masked_coordinate_tensor(mask, device="cpu"):
    """Normalized zyx coordinates of the nonzero voxels of mask."""
    axes = [t.linspace(-1, 1, size) for size in mask.shape]
    coords = t.stack(t.meshgrid(*axes, indexing="ij"), dim=3).view(-1, 3).to(device)
    return coords[t.as_tensor(mask).flatten().to(device) > 0, :]
