# Third Party
import numpy as np
import pytest
import torch as t

# Internal
import tests.helpers as helpers
from ftidir import config, inference, model

SHAPE = (16, 16, 16)


def gaussian_blob(center):
    return t.tensor(helpers.gaussian_blob(center, SHAPE), dtype=t.float32)


def make_config(epochs=30):
    return config.RegistrationConfig(
        network={"layers": [3, 32, 32, 3]},
        train={"epochs": epochs, "batch_size": 512, "seed": 0, "device": "cpu"},
    )


def make_registrator(tmp_path, cfg=None, voxel_size=(1, 1, 1)):
    return model.PairRegistrator(
        gaussian_blob((7, 8, 8)),
        gaussian_blob((9, 8, 8)),
        cfg or make_config(),
        voxel_size=voxel_size,
        save_folder=tmp_path,
    )


def test_fit_reduces_loss_on_cpu(tmp_path):
    registrator = make_registrator(tmp_path)

    registrator.fit()

    assert registrator.loss_list[-1] < registrator.loss_list[0]


def test_losses_include_final_epoch(tmp_path):
    registrator = make_registrator(tmp_path, make_config(epochs=7))

    registrator.fit()

    logged = model.read_losses(tmp_path)["loss"]
    np.testing.assert_allclose(logged, np.array(registrator.loss_list, dtype=float))
    assert logged[-1] != 0


def test_saved_networks_load(tmp_path):
    registrator = make_registrator(tmp_path, make_config(epochs=2))
    registrator.fit()
    registrator.save_networks()

    for direction, trained in registrator.directions().items():
        path = tmp_path / model.pair_network_name(direction)
        loaded = inference.load_network(registrator.cfg.network, path, "cpu")
        for a, b in zip(
            trained.state_dict().values(), loaded.state_dict().values(), strict=True
        ):
            t.testing.assert_close(a, b)


def test_losses_reload(tmp_path):
    registrator = make_registrator(tmp_path, make_config(epochs=4))
    registrator.fit()

    losses = model.read_losses(tmp_path)

    assert list(losses) == ["loss", "data_loss", "cycle_loss"]
    for name, curve in registrator.loss_curves().items():
        np.testing.assert_array_equal(losses[name], np.array(curve, dtype=float))


def test_fit_is_deterministic(tmp_path):
    first = make_registrator(tmp_path / "a", make_config(epochs=5))
    second = make_registrator(tmp_path / "b", make_config(epochs=5))

    first.fit()
    second.fit()

    assert first.loss_list == second.loss_list


def test_cycle_loss_is_not_evaluated_without_cycle_training(tmp_path, monkeypatch):
    cfg = make_config(epochs=5).model_copy(
        update={
            "cycle": config.CycleConfig(alpha=0),
            "regularization": config.RegularizationConfig(jacobian=False),
        }
    )
    registrator = make_registrator(tmp_path, cfg)

    def refuse(*args):
        raise AssertionError("cycle loss evaluated")

    monkeypatch.setattr(registrator, "cycle_loss", refuse)
    registrator.fit()

    np.testing.assert_array_equal(registrator.loss_list, registrator.data_loss_list)
    assert list(model.read_losses(tmp_path)) == ["loss", "data_loss"]


def test_cycle_loss_is_measured_in_mm(tmp_path):
    unit = make_registrator(tmp_path / "unit", make_config(epochs=1))
    coarse = make_registrator(
        tmp_path / "coarse", make_config(epochs=1), voxel_size=(2, 2, 2)
    )

    for registrator in [unit, coarse]:
        t.manual_seed(0)
        registrator.training_iteration(0)

    np.testing.assert_allclose(
        coarse.cycle_loss_list[0], 4 * unit.cycle_loss_list[0], rtol=1e-5
    )


def test_pair_training_rejects_a_time_encoding(tmp_path):
    cfg = make_config().model_copy(
        update={
            "network": config.NetworkConfig(
                layers=[7, 32, 32, 3], time_encoding="periodic"
            )
        }
    )

    with pytest.raises(ValueError, match="trained only by a sequence"):
        make_registrator(tmp_path, cfg)


def test_scheduled_alpha_starts_at_zero_then_ramps():
    term = config.CycleConfig(alpha=2.0, alpha_ramp=True)

    assert model.scheduled_alpha(term, 0, 100) == 0
    assert model.scheduled_alpha(term, 50, 100) == pytest.approx(1.0)
    constant = term.model_copy(update={"alpha_ramp": False})
    assert model.scheduled_alpha(constant, 0, 100) == 0
    assert model.scheduled_alpha(constant, 1, 100) == 2.0


def test_cosine_rate_decays_from_lr_to_zero():
    assert model.cosine_rate(2.0, 0, 10) == 2.0
    assert model.cosine_rate(2.0, 5, 10) == pytest.approx(1.0)
    assert model.cosine_rate(2.0, 10, 10) == pytest.approx(0.0)


def test_step_rate_matches_torch_step_lr():
    optimizer = t.optim.Adam([t.nn.Parameter(t.zeros(1))], lr=2.0)
    scheduler = t.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    for epoch in range(10):
        assert model.step_rate(2.0, epoch, 3, 0.5) == scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()


def test_pair_fit_follows_the_cosine_schedule(tmp_path):
    cfg = make_config(epochs=4)
    cfg = cfg.model_copy(
        update={"optim": cfg.optim.model_copy(update={"schedule": "cosine"})}
    )
    registrator = make_registrator(tmp_path, cfg)

    registrator.fit()

    expected = model.cosine_rate(cfg.optim.lr, 3, 4)
    assert registrator.optimizer.param_groups[0]["lr"] == pytest.approx(expected)
