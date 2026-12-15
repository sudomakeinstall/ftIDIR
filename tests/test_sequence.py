# Third Party
import numpy as np
import pydantic as pc
import pytest
import torch as t

# Internal
import tests.helpers as helpers
from ftidir import config, inference, model, sequence

SHAPE = (16, 16, 16)
FIT_EPOCHS = 150


def gaussian_blob(center):
    return t.tensor(helpers.gaussian_blob(center, SHAPE), dtype=t.float32)


def test_group_volumes_count_voxels_per_frame():
    maps = [np.array([0, 1, 1, 2]), np.array([1, 2, 2, 2])]

    volumes = sequence.group_volumes(maps, 2)

    np.testing.assert_array_equal(volumes, [[1, 2, 1], [1, 1, 3]])


def test_group_volumes_reject_missing_group():
    with pytest.raises(ValueError, match="missing"):
        sequence.group_volumes([np.array([0, 1]), np.array([0, 0])], 1)


def sequence_config(epochs=30, alpha_jacobian=0.05, time_omega=1.0):
    return config.RegistrationConfig(
        network={
            "layers": [7, 32, 32, 3],
            "time_encoding": "periodic",
            "time_period": 20,
            "time_omega": time_omega,
        },
        regularization={"alpha_jacobian": alpha_jacobian},
        train={"epochs": epochs, "batch_size": 256, "seed": 0, "device": "cpu"},
    )


def updated_config(epochs=30, **updates):
    return sequence_config(epochs=epochs).model_copy(update=updates)


def make_sequence(tmp_path, cfg=None, **kwargs):
    return sequence.SequenceRegistrator(
        [gaussian_blob((c, 8, 8)) for c in (6, 8, 10)],
        [0, 1, 2],
        cfg or sequence_config(),
        save_folder=tmp_path,
        **kwargs,
    )


def loss_fell(registrator) -> bool:
    """Whether the mean loss of the last ten epochs is below that of the first
    ten; single batches are too noisy to compare."""
    losses = registrator.loss_list
    return np.mean(losses[-10:]) < np.mean(losses[:10])


def test_sequence_fit_reduces_loss(tmp_path):
    registrator = make_sequence(tmp_path, sequence_config(epochs=FIT_EPOCHS))

    registrator.fit()

    assert loss_fell(registrator)
    assert list(model.read_losses(tmp_path)) == ["loss", "data_loss", "cycle_loss"]


def test_sequence_needs_two_frames(tmp_path):
    with pytest.raises(ValueError, match="two frames"):
        sequence.SequenceRegistrator(
            [gaussian_blob((8, 8, 8))], [0], sequence_config(), save_folder=tmp_path
        )


@pytest.mark.parametrize("time_omega", [1.0, 0.1])
def test_saved_network_reproduces_displacement_on_a_pair(tmp_path, time_omega):
    registrator = make_sequence(
        tmp_path, sequence_config(epochs=2, time_omega=time_omega)
    )
    registrator.fit()
    registrator.save_networks()
    pair_cfg = config.PairExperiment(
        registration=registrator.cfg,
        io={
            "img_source": "x",
            "img_target": "x",
            "img_source_frame": 0,
            "img_target_frame": 2,
        },
    )

    pair = inference.pair_networks(pair_cfg, tmp_path, "cpu")

    coords = t.rand(5, 3) * 2 - 1
    assert pair["target_to_source"].base is pair["source_to_target"].base
    for network, (t_at, t_to) in [
        (pair["target_to_source"], (2, 0)),
        (pair["source_to_target"], (0, 2)),
    ]:
        expected = registrator.displacement(
            coords, t.full((5,), float(t_at)), t.full((5,), float(t_to))
        )
        t.testing.assert_close(network(coords), expected)


def test_path_through_the_target_back_to_the_source_is_the_cycle_error(tmp_path):
    registrator = make_sequence(tmp_path)
    coords = t.rand(50, 3) * 2 - 1
    t_at, t_to = t.zeros(50), t.full((50,), 2.0)
    with t.no_grad():
        warped = coords + registrator.displacement(coords, t_at, t_to)
        direct = registrator.displacement(coords, t_at, t_at)

        cycle = registrator.path_error(coords, warped, t_to, t_at)
        through = registrator.path_error(coords, warped, t_to, t_at, direct)

    assert t.equal(direct, t.zeros_like(direct))
    assert t.equal(cycle, through)


@pytest.mark.parametrize("schedule", ["constant", "cosine", "step"])
def test_learning_rate_follows_the_schedule(tmp_path, schedule):
    cfg = sequence_config(epochs=4)
    cfg = cfg.model_copy(
        update={
            "optim": cfg.optim.model_copy(
                update={"schedule": schedule, "step_every": 2}
            )
        }
    )
    registrator = make_sequence(tmp_path, cfg)

    registrator.fit()

    expected = {
        "constant": cfg.optim.lr,
        "cosine": model.cosine_rate(cfg.optim.lr, 3, 4),
        "step": model.step_rate(cfg.optim.lr, 3, 2, 0.5),
    }[schedule]
    assert registrator.optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_chain_steps_go_both_ways_around_the_cycle():
    forward, backward = sequence.chain_steps(
        t.tensor([2, 5, 3]), t.tensor([5, 2, 3]), 6
    )

    assert forward.tolist() == [3, 3, 0]
    assert backward.tolist() == [3, 3, 6]


def chain_registrator(tmp_path, displacement):
    registrator = sequence.SequenceRegistrator(
        [gaussian_blob((8, 8, 8))] * 6,
        list(range(6)),
        sequence_config(),
        save_folder=tmp_path,
    )
    registrator.displacement = displacement
    return registrator


def test_chain_loss_is_zero_for_a_consistent_periodic_motion(tmp_path):
    def position(times):
        return t.stack([t.sin(2 * t.pi * times / 6), t.cos(2 * t.pi * times / 6)], 1)

    def displacement(coords, t_at, t_to):
        return 0.1 * t.cat(
            [position(t_to) - position(t_at), t.zeros_like(t_at)[:, None]], 1
        )

    registrator = chain_registrator(tmp_path, displacement)
    at, to = t.tensor([0, 1, 4, 3]), t.tensor([3, 5, 2, 3])
    coords = t.rand(4, 3)
    warped = coords + displacement(coords, at.float(), to.float())

    loss = registrator.chain_loss(coords, warped, at, to)

    assert loss.item() == pytest.approx(0, abs=1e-6)


def test_chain_ends_take_every_step_with_gradients(tmp_path):
    shift = t.tensor([0.01, 0.0, 0.0], requires_grad=True)
    registrator = chain_registrator(
        tmp_path, lambda coords, t_at, t_to: shift.expand_as(coords)
    )
    at, to = t.tensor([0, 2, 3]), t.tensor([3, 1, 3])
    coords = t.zeros(3, 3)
    forward, backward = sequence.chain_steps(at, to, 6)

    ends = registrator.chain_end(coords, at, forward, 1)
    ends[:, 0].sum().backward()

    t.testing.assert_close(ends[:, 0], 0.01 * forward.float())
    assert shift.grad[0].item() == forward.sum().item() == 8
    back_ends = registrator.chain_end(coords, at, backward, -1)
    t.testing.assert_close(back_ends[:, 0], 0.01 * backward.float())


def test_chain_fit_logs_its_loss(tmp_path):
    cfg = updated_config(epochs=3, chain=config.ChainConfig(alpha=1))

    registrator = make_sequence(tmp_path, cfg)
    registrator.fit()

    assert all(loss > 0 for loss in registrator.chain_loss_list)
    assert "chain_loss" in model.read_losses(tmp_path)


def test_point_sampling_draws_every_pair_including_a_frame_with_itself(tmp_path):
    masks = [np.zeros(SHAPE) for _ in range(3)]
    masks[0][:4], masks[2][-4:] = 1, 1
    registrator = make_sequence(tmp_path, updated_config(), masks=masks)
    t.manual_seed(0)

    coords, at, to, targets = registrator.sample_points()

    assert len(coords) == 256
    rows = (coords[:, 0] + 1) * (SHAPE[0] - 1) / 2
    assert ((rows < 3.5) | (rows > SHAPE[0] - 4.5)).all()
    assert set(zip(at.tolist(), to.tolist(), strict=True)) == {
        (a, b) for a in range(3) for b in range(3)
    }
    assert (at == to).float().mean().item() == pytest.approx(1 / 3, abs=0.1)
    assert t.equal(targets, t.ones(256))


def test_point_sampling_fit_with_the_chain_reduces_loss(tmp_path):
    cfg = updated_config(epochs=60, chain=config.ChainConfig(alpha=0.01))
    cfg = cfg.model_copy(
        update={
            "network": cfg.network.model_copy(update={"displacement": "direct"}),
        }
    )
    registrator = make_sequence(tmp_path, cfg)

    registrator.fit()

    assert loss_fell(registrator)
    assert "chain_loss" in model.read_losses(tmp_path)


def test_point_sampling_targets_are_group_volume_ratios(tmp_path):
    groups_of = [np.zeros(SHAPE, np.uint8) for _ in range(3)]
    for frame, size in enumerate([2, 4, 8]):
        groups_of[frame][:size] = 1
    cfg = updated_config(
        regularization=config.RegularizationConfig(jacobian_targets=True)
    )
    registrator = make_sequence(tmp_path, cfg, group_maps=groups_of, group_count=1)
    t.manual_seed(0)

    coords, at, to, targets = registrator.sample_points()

    sizes = t.tensor([2.0, 4.0, 8.0])
    in_group = (coords[:, 0] + 1) * (SHAPE[0] - 1) / 2 < sizes[at] - 0.5
    expected = t.where(in_group, sizes[to] / sizes[at], t.ones_like(targets))
    t.testing.assert_close(targets, expected)
    assert (targets != 1).any()


def test_frame_weights_draw_frames_in_proportion():
    t.manual_seed(0)

    at, to = sequence.sample_frame_indices(3, 30000, [6, 0, 1], "cpu")

    for frames in (at, to):
        counts = t.bincount(frames, minlength=3).float() / len(frames)
        t.testing.assert_close(counts, t.tensor([6 / 7, 0, 1 / 7]), atol=0.01, rtol=0)


def test_frame_weights_must_match_the_frame_count():
    with pytest.raises(ValueError, match="2 frame weights for 3 frames"):
        sequence.sample_frame_indices(3, 10, [1, 1], "cpu")


def test_frame_weights_need_a_positive_weight():
    cfg = updated_config().model_dump()
    cfg["train"] |= {"frame_weights": [0, 0, 0]}

    with pytest.raises(pc.ValidationError, match="frame_weights"):
        config.RegistrationConfig(**cfg)


def distance_registrator(tmp_path, centers):
    cfg = updated_config(epochs=5, distance=config.DistanceConfig(alpha=1))
    frames = [gaussian_blob(center) for center in centers]
    channels = [blob.numpy()[None] - 0.5 for blob in frames]
    return sequence.SequenceRegistrator(
        frames,
        list(range(len(frames))),
        cfg,
        distances=channels,
        save_folder=tmp_path,
    )


def test_distance_loss_is_zero_only_where_the_channels_match(tmp_path):
    coords = t.rand(40, 3) * 2 - 1
    at, to = t.zeros(40, dtype=t.long), t.ones(40, dtype=t.long)

    same = distance_registrator(tmp_path, [(8, 8, 8)] * 2)
    moved = distance_registrator(tmp_path, [(6, 8, 8), (10, 8, 8)])

    assert same.distance_loss(coords, coords, at, to).item() == 0
    assert moved.distance_loss(coords, coords, at, to).item() > 0


def test_distance_fit_logs_its_loss(tmp_path):
    registrator = distance_registrator(tmp_path, [(6, 8, 8), (8, 8, 8), (10, 8, 8)])

    registrator.fit()

    assert all(loss > 0 for loss in registrator.distance_loss_list)
    assert "distance_loss" in model.read_losses(tmp_path)


def test_distance_loss_needs_channels(tmp_path):
    cfg = updated_config(distance=config.DistanceConfig(alpha=1))

    with pytest.raises(ValueError, match="distance channels"):
        make_sequence(tmp_path, cfg)


def test_sequence_fit_with_annealing(tmp_path):
    cfg = sequence_config(epochs=FIT_EPOCHS)
    cfg.network.position_frequencies = 2
    cfg.network.position_anneal = 0.5
    registrator = make_sequence(tmp_path, cfg)

    registrator.fit()

    assert registrator.base.encoding_progress == 1.0
    assert loss_fell(registrator)


def test_cycle_error_is_not_evaluated_without_cycle_training(tmp_path, monkeypatch):
    cfg = updated_config(epochs=3, cycle=config.CycleConfig(alpha=0))
    registrator = make_sequence(tmp_path, cfg)

    def refuse(*args):
        raise AssertionError("cycle error evaluated")

    monkeypatch.setattr(registrator, "path_error", refuse)
    registrator.fit()

    assert "cycle_loss" not in model.read_losses(tmp_path)
