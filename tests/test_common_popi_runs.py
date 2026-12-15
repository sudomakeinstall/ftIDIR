# System
import json
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.popi_runs as popi_runs
import tests.helpers as helpers


def write_run(run: pl.Path, expiration: int, sampled: bool):
    for frame in range(1, expiration + 1):
        metrics = {
            "landmarks_extreme_error_target_to_source_mm": float(frame),
            "train_seconds": 2.0,
        }
        if sampled:
            metrics["landmarks_sampled_error_target_to_source_mm"] = float(frame)
        (run / f"pair_0_{frame}").mkdir(parents=True)
        (run / f"pair_0_{frame}" / "metrics.json").write_text(json.dumps(metrics))
    (run / "metrics.json").write_text(json.dumps({"train_seconds": 40.0}))
    folding = [
        {"at": at, "to": to, "folded_fraction": 0.0}
        for frame in range(1, 10)
        for at, to in [(0, frame), (frame, 0)]
    ]
    (run / "folding.json").write_text(json.dumps(folding))
    rows = [{"frame": frame, "tracked_mm": 10.0 + frame} for frame in range(10)]
    for name in ["tracking.json", "tracking_reverse.json"]:
        (run / name).write_text(json.dumps({"extreme": {"0": rows}}))


def test_run_values_use_the_case_expiration_and_skip_missing_sampled(tmp_path):
    write_run(tmp_path / "a", 6, True)
    write_run(tmp_path / "b", 5, False)

    found = popi_runs.run_values(tmp_path / "a", 6, False)
    assert found == {
        "extreme": 6.0,
        "seconds": 40.0,
        "forward": 16.0,
        "reverse": 16.0,
        "sampled": 3.0,
        "folded": 0.0,
    }
    assert "sampled" not in popi_runs.run_values(tmp_path / "b", 5, False)


def test_run_values_scale_a_pairwise_time_and_need_tracking(tmp_path):
    write_run(tmp_path, 5, False)
    assert popi_runs.run_values(tmp_path, 5, True)["seconds"] == 17 * 2.0
    (tmp_path / "tracking.json").unlink()
    assert popi_runs.run_values(tmp_path, 5, True) is None


def test_case_table_fills_missing_landmark_sets_with_nan():
    found = {
        "case1": {
            "extreme": 1.0,
            "forward": 2.0,
            "reverse": 3.0,
            "sampled": 4.0,
            "folded": 0.5,
            "seconds": 10.0,
        },
        "case2": {"extreme": 5.0, "forward": 6.0, "reverse": 7.0, "seconds": 20.0},
    }
    np.testing.assert_array_equal(
        popi_runs.case_table(found, ["case1", "case2"]),
        [[1, 5], [2, 6], [3, 7], [4, np.nan], [np.nan] * 2, [0.5, np.nan], [10, 20]],
    )


def test_run_values_skip_sampled_without_the_pairs_before_expiration(tmp_path):
    write_run(tmp_path, 5, True)
    for frame in range(1, 5):
        (tmp_path / f"pair_0_{frame}" / "metrics.json").unlink()
    assert "sampled" not in popi_runs.run_values(tmp_path, 5, True)


def test_pair_folding_averages_the_pairs_from_frame_0_to_last(tmp_path):
    folding = [
        {"at": 0, "to": 1, "folded_fraction": 0.01},
        {"at": 1, "to": 0, "folded_fraction": 0.03},
        {"at": 0, "to": 2, "folded_fraction": 0.5},
        {"at": 1, "to": 2, "folded_fraction": 0.5},
    ]
    (tmp_path / "folding.json").write_text(json.dumps(folding))
    assert np.isclose(popi_runs.dirlab_runs.pair_folding(tmp_path, 1), 2.0)
    assert np.isnan(popi_runs.dirlab_runs.pair_folding(tmp_path / "none", 1))


def test_run_values_read_inhalation_from_the_pairs_after_expiration(tmp_path):
    write_run(tmp_path, 9, True)
    assert popi_runs.run_values(tmp_path, 5, False)["inhalation"] == 7.5
    assert popi_runs.run_values(tmp_path, 6, False)["inhalation"] == 8.0


def test_run_values_skip_inhalation_without_every_pair(tmp_path):
    write_run(tmp_path, 8, True)
    assert "inhalation" not in popi_runs.run_values(tmp_path, 5, False)


def test_run_values_read_a_taylor_runs_own_inference(tmp_path):
    write_run(tmp_path, 5, False)
    cfg = popi_runs.consistency_cli.config.load_config(
        popi_runs.consistency_cli.config.SequenceExperiment,
        helpers.CONFIGS / "dirlab_temporal_idir.toml",
        ["--inference.mode", "cycle", "--inference.taylor_order", "1"],
    )
    popi_runs.consistency_cli.config.save_config(cfg, tmp_path / "config.resolved.toml")
    assert popi_runs.run_values(tmp_path, 5, False) is None

    rows = [{"frame": frame, "tracked_mm": 1.0 + frame} for frame in range(10)]
    for name in ["tracking_taylor.json", "tracking_reverse_taylor.json"]:
        (tmp_path / name).write_text(json.dumps({"extreme": {"0": rows}}))
    folding = [{"at": 0, "to": frame, "folded_fraction": 0.5} for frame in range(1, 6)]
    (tmp_path / "folding_taylor.json").write_text(json.dumps(folding))

    found = popi_runs.run_values(tmp_path, 5, False)
    assert (found["forward"], found["folded"]) == (6.0, 50.0)
