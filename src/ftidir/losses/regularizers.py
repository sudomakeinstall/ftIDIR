# Third Party
import torch as t

# Internal
from ftidir import geometry


def _clipped_det(input_coords, output):
    """Jacobian determinant of the transform of displacement output, clipped to
    [0.1, 10]."""
    det = t.det(geometry.compute_jacobian_matrix(input_coords, output))
    return t.clip(det, min=0.1, max=10)


def _balanced(ratio):
    """Mean of ratio + 1/ratio - 2: zero at 1, and equal for a ratio and its
    reciprocal, so that growth and shrinkage are penalized alike."""
    # ones / x (not 1 / x) keeps the backward kernel, and results, bitwise stable.
    return t.mean(ratio - 1 + t.ones_like(ratio) / ratio - 1)


def balanced_jacobian_loss(input_coords, output):
    """Balanced Jacobian loss of ccIDIR (van Harten et al., 2024)."""
    return _balanced(_clipped_det(input_coords, output))


def compute_bending_energy(input_coords, output):
    """IDIR's bending energy (Wolterink et al., 2022): the mean squared second
    derivatives. IDIR's code also divides by the batch size, so its weight of
    10 at 10,000 points is 1e-3 here."""
    jacobian_matrix = geometry.compute_jacobian_matrix(
        input_coords, output, add_identity=False
    )

    dx_xyz = t.zeros(input_coords.shape[0], 3, 3, device=input_coords.device)
    dy_xyz = t.zeros(input_coords.shape[0], 3, 3, device=input_coords.device)
    dz_xyz = t.zeros(input_coords.shape[0], 3, 3, device=input_coords.device)
    for i in range(3):
        dx_xyz[:, i, :] = geometry.gradient(input_coords, jacobian_matrix[:, i, 0])
        dy_xyz[:, i, :] = geometry.gradient(input_coords, jacobian_matrix[:, i, 1])
        dz_xyz[:, i, :] = geometry.gradient(input_coords, jacobian_matrix[:, i, 2])

    dx_xyz = t.square(dx_xyz)
    dy_xyz = t.square(dy_xyz)
    dz_xyz = t.square(dz_xyz)

    # IDIR's code weights the yz cross term 1, not 2 as in its paper; kept to
    # match the code that gave its published results.
    loss = t.mean(dx_xyz[:, :, 0]) + t.mean(dy_xyz[:, :, 1]) + t.mean(dz_xyz[:, :, 2])
    loss += (
        2 * t.mean(dx_xyz[:, :, 1])
        + 2 * t.mean(dx_xyz[:, :, 2])
        + t.mean(dy_xyz[:, :, 2])
    )

    return loss


def targeted_jacobian_loss(input_coords, output, target_det):
    """Balanced Jacobian loss around a per-point target determinant instead of
    1; with all targets 1 it equals balanced_jacobian_loss."""
    return _balanced(_clipped_det(input_coords, output) / target_det)
