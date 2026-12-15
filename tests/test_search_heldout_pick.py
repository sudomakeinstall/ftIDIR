# Third Party
import tomlkit as tk

# Internal
import experiments.search.heldout_pick as heldout_pick
from ftidir import config

BASE = """\
# A comment that is dropped

[io]
img = "a.nii.gz"

[registration.network]
layers = [7, 64, 3]
time_encoding = "periodic"

[registration.train]
epochs = 100
"""


def test_final_run_adds_taylor_only_if_selected():
    greedy = [{"selected": "x"}, {"selected": "y"}, {"selected": None}]
    tuning = [{"stage": "C", "pick": "c_lr"}, {"stage": "Taylor", "selected": False}]

    assert heldout_pick.final_run(greedy, tuning) == "ft_x_y_c_lr"
    tuning[1]["selected"] = True
    assert heldout_pick.final_run(greedy, tuning) == "ft_x_y_c_lr_taylor_1"
    tuning[1]["selected"] = 2
    assert heldout_pick.final_run(greedy, tuning) == "ft_x_y_c_lr_taylor_2"
    tuning[1]["selected"] = 0
    assert heldout_pick.final_run(greedy, tuning) == "ft_x_y_c_lr"


def test_tuned_config_applies_overrides_typed_and_drops_io(tmp_path):
    base = tmp_path / "base.toml"
    base.write_text(BASE)
    overrides = [
        "--registration.train.epochs",
        "50",
        "--registration.optim.lr",
        "3e-4",
        "--registration.cycle.alpha_ramp",
        "true",
    ]

    text = heldout_pick.tuned_config(base, overrides)
    data = tk.parse(text).unwrap()

    assert "io" not in data
    assert "A comment" not in text
    assert data["registration"] == {
        "network": {"layers": [7, 64, 3], "time_encoding": "periodic"},
        "train": {"epochs": 50},
        "optim": {"lr": 3e-4},
        "cycle": {"alpha_ramp": True},
    }
    tuned = tmp_path / "tuned.toml"
    tuned.write_text(text)
    assert config.load_config(
        config.SequenceExperiment, tuned, ["--io.img", "a.nii.gz"]
    ) == config.load_config(config.SequenceExperiment, base, overrides)
