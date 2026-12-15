# Third Party
import numpy as np
import torch as t


def anneal_weights(count: int, progress: float, device=None) -> t.Tensor:
    """Weight of each frequency 2^k at progress (0 to 1) of a coarse-to-fine
    ramp (BARF): 0 until k / count, rising along a half cosine to 1 at
    (k + 1) / count."""
    reach = t.clamp(progress * count - t.arange(count, device=device), 0, 1)
    return (1 - t.cos(reach * np.pi)) / 2


def harmonic_encoding(
    coords: t.Tensor, count: int, progress: float | None = None
) -> t.Tensor:
    """sin and cos of coordinates shifted from [-1, 1] to [1, 2] at frequencies
    2^0 ... 2^(count - 1), then the coordinates themselves (Temporal-IDIR);
    with progress, each frequency is weighted by anneal_weights."""
    frequencies = t.exp2(t.arange(count, dtype=coords.dtype, device=coords.device))
    shifted = (coords + 1) / 2 + 1
    angles = shifted[..., None] * frequencies
    sines, cosines = t.sin(angles), t.cos(angles)
    if progress is not None:
        weights = anneal_weights(count, progress, coords.device).to(coords.dtype)
        sines, cosines = sines * weights, cosines * weights
    return t.cat([sines.flatten(-2), cosines.flatten(-2), coords], -1)


class Siren(t.nn.Module):
    """Dense network with sine activations.

    layers -- node count per layer, e.g. [3, 256, 256, 3]
    omega -- frequency factor applied before each activation
    first_fan_in -- input count the first layer's init is scaled for; the
        layer's own input count if unset
    position_frequencies -- harmonic encoding of the first three inputs
        (harmonic_encoding), widening the first layer
    skip_connection -- concatenate the (encoded) input to the output of the
        middle hidden layer
    output_scale -- initialize the output weights uniform in +-output_scale
        instead of the SIREN range

    encoding_progress weights the harmonic encoding's frequencies
    (anneal_weights) while set; training sets it, None uses them all.
    """

    def __init__(
        self,
        layers,
        omega=30,
        first_fan_in=None,
        position_frequencies=0,
        skip_connection=False,
        output_scale=None,
    ):
        super().__init__()
        self.n_layers = len(layers) - 1
        self.omega = omega
        self.position_frequencies = position_frequencies
        self.encoding_progress = None
        input_count = layers[0] + 6 * position_frequencies
        first_fan_in = first_fan_in or input_count
        self.skip_layer = self.n_layers // 2 if skip_connection else None

        self.layers = []
        for i in range(self.n_layers):
            fan_in = input_count if i == 0 else layers[i]
            if self.skip_layer is not None and i == self.skip_layer + 1:
                fan_in += input_count
            self.layers.append(t.nn.Linear(fan_in, layers[i + 1]))

            with t.no_grad():
                if i == 0:
                    bound = 1 / first_fan_in
                elif output_scale is not None and i == self.n_layers - 1:
                    bound = output_scale
                else:
                    bound = np.sqrt(6 / layers[i]) / self.omega
                self.layers[-1].weight.uniform_(-bound, bound)

        self.layers = t.nn.Sequential(*self.layers)

    def forward(self, x):
        if self.position_frequencies:
            x = t.cat(
                [
                    harmonic_encoding(
                        x[:, :3], self.position_frequencies, self.encoding_progress
                    ),
                    x[:, 3:],
                ],
                -1,
            )
        x0 = x
        for i, layer in enumerate(self.layers[:-1]):
            x = t.sin(self.omega * layer(x))
            if i == self.skip_layer:
                x = t.cat([x, x0], -1)
        return self.layers[-1](x)


def periodic_encoding(times, period, scale=1.0):
    """sin/cos of each time's phase, scaled so that the network's frequency in
    time is scale times its frequency in space."""
    phase = 2 * np.pi * times / period
    return scale * t.stack([t.sin(phase), t.cos(phase)], -1)


def time_pair_displacement(base, coords, t_at, t_to, period, scale=1.0, direct=False):
    """Displacement of each point from frame t_at to frame t_to (per-point
    tensors): the base network's output at (t_at, t_to) minus that at
    (t_at, t_at), so zero where t_at == t_to, or with direct the output alone
    (Temporal-IDIR)."""
    code_at = periodic_encoding(t_at, period, scale)

    def evaluate(t_query):
        code = t.cat([code_at, periodic_encoding(t_query, period, scale)], -1)
        return base(t.cat([coords, code], -1))

    if direct:
        return evaluate(t_to)
    return evaluate(t_to) - evaluate(t_at)


class TimePairField(t.nn.Module):
    """Displacement from points in frame t_at to frame t_to, from a base network
    of position and both frame phases (time_pair_displacement)."""

    def __init__(self, base, t_at, t_to, period, scale=1.0, direct=False):
        super().__init__()
        self.base = base
        self.t_at, self.t_to = t_at, t_to
        self.period, self.scale = period, scale
        self.direct = direct

    def forward(self, coords):
        def times(value):
            return t.full(
                coords.shape[:1], value, dtype=coords.dtype, device=coords.device
            )

        return time_pair_displacement(
            self.base,
            coords,
            times(self.t_at),
            times(self.t_to),
            self.period,
            self.scale,
            self.direct,
        )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
