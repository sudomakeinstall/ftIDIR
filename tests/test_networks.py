# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import networks

LAYERS = [3, 256, 256, 256, 3]


def test_output_shape():
    assert networks.Siren(LAYERS, omega=32)(t.zeros(17, 3)).shape == (17, 3)


def test_parameter_count_is_unchanged():
    assert networks.count_parameters(networks.Siren(LAYERS)) == 133379


def test_siren_init_ranges():
    omega = 32
    siren = networks.Siren(LAYERS, omega=omega)

    first, *hidden = [layer.weight for layer in siren.layers]

    assert first.abs().max() <= 1 / LAYERS[0]
    for weight in hidden:
        assert weight.abs().max() <= np.sqrt(6 / weight.shape[1]) / omega


def test_siren_first_fan_in_scales_first_layer_init():
    siren = networks.Siren([7, 32, 3], first_fan_in=3)

    assert 1 / 7 < siren.layers[0].weight.abs().max() <= 1 / 3


def time_pair(t_at, t_to, direct=False):
    t.manual_seed(0)
    return networks.TimePairField(
        networks.Siren([7, 32, 3]), t_at, t_to, 20, direct=direct
    )


def test_time_pair_field_is_zero_for_equal_times():
    assert time_pair(4, 4)(t.rand(9, 3)).abs().max() == 0


def test_time_pair_field_depends_on_both_times():
    coords = t.rand(9, 3)

    base = time_pair(0, 8)(coords)

    assert not t.allclose(base, time_pair(0, 9)(coords))
    assert not t.allclose(base, time_pair(1, 8)(coords))


def test_time_pair_field_is_periodic():
    coords = t.rand(9, 3)

    t.testing.assert_close(time_pair(0, 8)(coords), time_pair(20, 28)(coords))


def test_periodic_encoding_scale():
    times = t.tensor([0.0, 5.0])

    code = networks.periodic_encoding(times, 20, scale=0.5)

    t.testing.assert_close(code, 0.5 * networks.periodic_encoding(times, 20))
    t.testing.assert_close(code[1], t.tensor([0.5, 0.0]), atol=1e-6, rtol=0)


def test_direct_time_pair_field_is_the_base_output():
    coords = t.rand(9, 3)
    field = time_pair(4, 4, direct=True)
    code = networks.periodic_encoding(t.full((9,), 4.0), 20)

    displacement = field(coords)

    t.testing.assert_close(displacement, field.base(t.cat([coords, code, code], -1)))
    assert displacement.abs().max() > 0


def test_harmonic_encoding_values():
    coords = t.tensor([[-1.0, 0.0, 1.0]])

    code = networks.harmonic_encoding(coords, 2)

    angles = t.tensor([1.0, 2.0, 1.5, 3.0, 2.0, 4.0])
    t.testing.assert_close(code, t.cat([angles.sin(), angles.cos(), coords[0]])[None])


def test_position_encoding_widens_only_the_first_layer():
    siren = networks.Siren([7, 32, 32, 3], position_frequencies=6)

    assert siren.layers[0].in_features == 7 + 36
    assert siren.layers[0].weight.abs().max() <= 1 / 43
    assert siren(t.zeros(5, 7)).shape == (5, 3)


def test_skip_connection_feeds_the_input_after_the_middle_layer():
    siren = networks.Siren(
        [7, 32, 32, 32, 32, 32, 3], position_frequencies=6, skip_connection=True
    )

    assert [layer.in_features for layer in siren.layers] == [43, 32, 32, 32, 75, 32]
    assert siren(t.zeros(5, 7)).shape == (5, 3)


def test_output_scale_bounds_only_the_output_weights():
    siren = networks.Siren(LAYERS, omega=32, output_scale=1e-3)

    assert siren.layers[-1].weight.abs().max() <= 1e-3
    assert siren.layers[-2].weight.abs().max() > 1e-3


def test_default_siren_is_unchanged_by_the_new_options():
    t.manual_seed(0)
    before = networks.Siren(LAYERS, omega=32)
    t.manual_seed(0)
    after = networks.Siren(
        LAYERS, omega=32, position_frequencies=0, skip_connection=False
    )

    for a, b in zip(before.parameters(), after.parameters(), strict=True):
        t.testing.assert_close(a, b, rtol=0, atol=0)


def test_anneal_weights_fade_frequencies_in_coarse_to_fine():
    t.testing.assert_close(networks.anneal_weights(4, 0.0), t.zeros(4))
    t.testing.assert_close(networks.anneal_weights(4, 0.5), t.tensor([1.0, 1, 0, 0]))
    assert t.equal(networks.anneal_weights(4, 1.0), t.ones(4))


def test_annealed_encoding_ends_as_the_plain_encoding():
    coords = t.rand(5, 3, generator=t.Generator().manual_seed(0)) * 2 - 1

    start = networks.harmonic_encoding(coords, 3, progress=0.0)
    end = networks.harmonic_encoding(coords, 3, progress=1.0)

    assert t.equal(start, t.cat([t.zeros(5, 18), coords], -1))
    assert t.equal(end, networks.harmonic_encoding(coords, 3))
