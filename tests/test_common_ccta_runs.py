# System
import json
import pathlib as pl

# Third Party
import numpy as np
import pytest

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design

FRAMES = 6
ES = 3


def write_run(run: pl.Path, tracking: bool):
    for frame in range(1, FRAMES):
        metrics = {
            "dice_target_to_source": {"mean": 0.9 if frame == ES else 0.8},
            "dice_initial": {"mean": 0.5 if frame == ES else 0.7},
            "train_seconds": 2.0 + frame,
        }
        (run / f"pair_0_{frame}").mkdir(parents=True)
        (run / f"pair_0_{frame}" / "metrics.json").write_text(json.dumps(metrics))
    (run / "metrics.json").write_text(json.dumps({"train_seconds": 40.0}))
    folding = [
        {"at": at, "to": to, "folded_fraction": 0.01}
        for frame in range(1, FRAMES)
        for at, to in [(0, frame), (frame, 0)]
    ]
    (run / "folding.json").write_text(json.dumps(folding))
    if tracking:
        routes = {"forward": {"mean": 0.85}, "reverse": {"mean": 0.75}}
        (run / "label_tracking.json").write_text(json.dumps({f"0_{ES}": routes}))


def test_run_values_split_es_from_the_other_frames(tmp_path):
    write_run(tmp_path, True)

    found = ccta_runs.run_values(tmp_path, ES, FRAMES, False)

    assert found["extreme"] == pytest.approx(0.9)
    assert found["sampled"] == pytest.approx(0.8)
    assert (found["forward"], found["reverse"]) == (0.85, 0.75)
    assert found["unregistered"] == pytest.approx(
        {"extreme": 0.5, "forward": 0.5, "reverse": 0.5, "sampled": 0.7}
    )
    assert found["folded"] == pytest.approx(1.0)
    assert found["seconds"] == 40.0


def test_run_values_scale_a_pairwise_time_and_wait_for_tracking(tmp_path):
    write_run(tmp_path, False)

    found = ccta_runs.run_values(tmp_path, ES, FRAMES, True)

    assert found["seconds"] == pytest.approx(design.pairs_charged(FRAMES) * 5.0)
    assert "forward" not in found


def test_run_values_need_every_pair_from_ed(tmp_path):
    write_run(tmp_path, True)
    (tmp_path / "pair_0_2" / "metrics.json").unlink()

    assert ccta_runs.run_values(tmp_path, ES, FRAMES, False) is None


def test_case_table_fills_missing_groups_with_nan(tmp_path):
    write_run(tmp_path / "a", True)
    write_run(tmp_path / "b", False)
    found = {
        name: ccta_runs.run_values(tmp_path / name, ES, FRAMES, False)
        for name in ["a", "b"]
    }

    table = ccta_runs.case_table(found, ["a", "b"])

    assert table.shape == (len(ccta_runs.design.KEYS) + 2, 2)
    forward = ccta_runs.design.KEYS.index("forward")
    assert table[forward, 0] == 0.85
    assert np.isnan(table[forward, 1])
