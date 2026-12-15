# System
import pathlib as pl

# Third Party
import numpy as np
import pytest

# Internal
import tests.helpers as helpers
from ftidir import config
from ftidir.cli import consistency as consistency_cli


def test_landmark_tracking_reports_frames_with_landmarks_and_the_closure():
    shifts = [0.0, 0.5, 0.25]
    displacement = helpers.shifts_displacement(shifts)

    image = helpers.plain_image(np.zeros((5, 5, 5)), spacing=(1.0, 1.0, 2.0))
    start = np.array([[2.0, 2, 2], [1, 2, 3]])
    landmarks = {0: start, 1: start + [1, 0, 0]}

    results = consistency_cli.landmark_tracking(
        displacement, landmarks, 0, 3, image, False, "cpu"
    )

    assert [(r["step"], r["frame"]) for r in results] == [(1, 1), (3, 0)]
    for entry in results:
        assert entry["tracked_mm"] == pytest.approx(0, abs=1e-5)
        assert entry["direct_mm"] == pytest.approx(0, abs=1e-5)
    assert results[0]["initial_mm"] == pytest.approx(2.0)
    assert results[1]["initial_mm"] == pytest.approx(0)


def test_landmark_tracking_skips_the_direct_error_outside_direct_frames():
    def displacement(at, to):
        assert (at, to) != (0, 2)
        return helpers.translation(0.0, 0, 0)

    image = helpers.plain_image(np.zeros((5, 5, 5)))
    start = np.array([[2.0, 2, 2]])
    landmarks = {0: start, 1: start, 2: start}

    results = consistency_cli.landmark_tracking(
        displacement, landmarks, 0, 3, image, False, "cpu", direct_frames={0, 1}
    )

    assert [r["frame"] for r in results] == [1, 2, 0]
    assert "direct_mm" in results[0]
    assert "direct_mm" not in results[1]
    assert "tracked_mm" in results[1]


def test_reverse_landmark_tracking_reaches_the_landmarks_the_other_way():
    shifts = [0.0, 0.5, 0.25, 0.1]
    displacement = helpers.shifts_displacement(shifts)

    image = helpers.plain_image(np.zeros((5, 5, 5)), spacing=(1.0, 1.0, 2.0))
    start = np.array([[2.0, 2, 2], [1, 2, 3]])
    landmarks = {0: start, 1: start + [1, 0, 0]}

    results = consistency_cli.landmark_tracking(
        displacement, landmarks, 0, 4, image, False, "cpu", direction=-1
    )

    assert [(r["step"], r["frame"]) for r in results] == [(3, 1), (4, 0)]
    for entry in results:
        assert entry["tracked_mm"] == pytest.approx(0, abs=1e-5)


def test_direct_frames_of_a_pairwise_method_are_its_partners():
    pairs = [(0, 1), (0, 2), (3, 0)]

    assert consistency_cli.direct_frames(pairs, 0, "pairwise") == {1, 2, 3}
    assert consistency_cli.direct_frames(pairs, 0, "sequence") is None


def test_output_paths_end_in_taylor_only_for_taylor(tmp_path):
    assert consistency_cli.output_path(tmp_path, "folding", False).name == (
        "folding.json"
    )
    assert consistency_cli.output_path(tmp_path, "folding", True).name == (
        "folding_taylor.json"
    )


def saved_run(path: pl.Path, cls, base: str, overrides: list[str]):
    path.mkdir(parents=True, exist_ok=True)
    cfg = config.load_config(cls, helpers.CONFIGS / base, overrides)
    config.save_config(cfg, path / "config.resolved.toml")


@pytest.mark.parametrize(
    ("mode", "order", "expected"),
    [("cycle", "1", "folding_taylor.json"), ("forward", "1", "folding.json")],
)
def test_own_path_follows_a_sequence_runs_inference(tmp_path, mode, order, expected):
    saved_run(
        tmp_path,
        config.SequenceExperiment,
        "dirlab_temporal_idir.toml",
        ["--inference.mode", mode, "--inference.taylor_order", order],
    )

    assert consistency_cli.own_path(tmp_path, "folding").name == expected


def test_own_path_reads_a_pairwise_runs_first_pair(tmp_path):
    saved_run(
        tmp_path / "pair_0_1",
        config.PairExperiment,
        "dirlab_pair.toml",
        ["--inference.mode", "cycle", "--inference.taylor_order", "2"],
    )

    assert consistency_cli.inference_order(tmp_path) == 2
    assert consistency_cli.own_path(tmp_path, "drift").name == "drift_taylor.json"


def test_own_path_is_the_networks_output_for_a_run_without_a_config(tmp_path):
    assert consistency_cli.own_path(tmp_path / "none", "folding").name == (
        "folding.json"
    )
