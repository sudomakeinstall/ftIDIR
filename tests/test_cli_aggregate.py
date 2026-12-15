# Third Party
import numpy as np
import pytest
import torch as t

# Internal
from ftidir.cli import aggregate


def pair_metrics(median_ts, median_st, ratio=2.0):
    return {
        "dice_initial": {"mean": 0.5},
        "dice_target_to_source": {"LV": 0.9, "mean": 0.9},
        "dice_source_to_target": {"LV": 0.7, "mean": 0.7},
        "volume_ratio_true": {"LV": ratio},
        "jacobian_median_target_to_source": {"LV": median_ts},
        "jacobian_median_source_to_target": {"LV": median_st},
    }


def test_log_volume_error_is_zero_for_exact_ratios():
    metrics = pair_metrics(2.0, 0.5)

    assert aggregate.log_volume_error(metrics, "target_to_source") == 0
    assert aggregate.log_volume_error(metrics, "source_to_target") == 0


def test_log_volume_error_is_symmetric_in_over_and_underestimation():
    over, under = pair_metrics(4.0, 1.0), pair_metrics(1.0, 0.25)

    np.testing.assert_allclose(
        aggregate.log_volume_error(over, "target_to_source"), np.log(2)
    )
    np.testing.assert_allclose(
        aggregate.log_volume_error(under, "target_to_source"), np.log(2)
    )
    np.testing.assert_allclose(
        aggregate.log_volume_error(over, "source_to_target"), np.log(2)
    )


def test_pair_rows_without_folding_metric():
    rows = aggregate.pair_rows("s", "m", 0, 8, pair_metrics(2.0, 0.5))

    assert [r["direction"] for r in rows] == ["target_to_source", "source_to_target"]
    assert rows[1]["dice"] == 0.7 and rows[1]["dice_LV"] == 0.7
    assert rows[0]["folded_fraction"] is None


def test_pair_rows_take_surface_distances_per_direction():
    metrics = pair_metrics(2.0, 0.5) | {
        "hd95_target_to_source": {"LV": 3.0, "mean": 3.0},
        "hd95_source_to_target": {"LV": 4.0, "mean": 4.0},
        "assd_target_to_source": {"LV": 1.0, "mean": 1.0},
        "assd_source_to_target": {"LV": 2.0, "mean": 2.0},
    }

    rows = aggregate.pair_rows("s", "m", 0, 8, metrics)

    assert [r["hd95"] for r in rows] == [3.0, 4.0]
    assert [r["assd"] for r in rows] == [1.0, 2.0]
    assert rows[1]["hd95_LV"] == 4.0


def test_pair_rows_without_surface_distances():
    rows = aggregate.pair_rows("s", "m", 0, 8, pair_metrics(2.0, 0.5))

    assert rows[0]["hd95"] is None and "hd95_LV" not in rows[0]


def test_reference_curve_uses_the_other_frame_of_each_pair():
    rows = [
        {"method": "m", "source": 0, "target": 8, "dice": 0.8},
        {"method": "m", "source": 0, "target": 8, "dice": 0.6},
        {"method": "m", "source": 8, "target": 3, "dice": 0.9},
        {"method": "other", "source": 8, "target": 4, "dice": 0.1},
    ]

    assert aggregate.reference_curve(rows, "m", 8, "dice") == ([0, 3], [0.7, 0.9])


def save_weights(path, *shapes):
    path.parent.mkdir(parents=True, exist_ok=True)
    t.save({f"w{i}": t.zeros(shape) for i, shape in enumerate(shapes)}, path)


def test_network_files_of_a_sequence_are_its_network(tmp_path):
    for name in ["network.pth", "pair_0_1/network_target_to_source.pth"]:
        save_weights(tmp_path / name, (2,))

    files = aggregate.network_files("sequence", tmp_path, [(0, 1)])

    assert files == [tmp_path / "network.pth"]


def test_network_files_of_pairwise_runs_include_both_directions(tmp_path):
    for name in [
        "pair_0_1/network_target_to_source.pth",
        "pair_0_1/network_source_to_target.pth",
    ]:
        save_weights(tmp_path / name, (2,))
    save_weights(tmp_path / "pair_0_2/network_target_to_source.pth", (2,))

    files = aggregate.network_files("pairwise", tmp_path, [(0, 1), (0, 2)])

    assert len(files) == 3


def test_network_files_leave_out_pairs_outside_the_evaluation(tmp_path):
    for name in [
        "pair_0_1/network_target_to_source.pth",
        "pair_1_2/network_target_to_source.pth",
    ]:
        save_weights(tmp_path / name, (2,))

    files = aggregate.network_files("pairwise", tmp_path, [(0, 1)])

    assert files == [tmp_path / "pair_0_1/network_target_to_source.pth"]


def test_storage_counts_networks_and_parameters(tmp_path):
    save_weights(tmp_path / "a.pth", (3, 4), (4,))
    save_weights(tmp_path / "b.pth", (5,))

    summary = aggregate.storage([tmp_path / "a.pth", tmp_path / "b.pth"])

    assert summary["networks"] == 2
    assert summary["parameters"] == 21
    assert summary["weights_mb"] > 0


def test_similarity_summary_averages_entries_and_tolerates_missing():
    results = [
        {"at": 0, "to": 1, "ncc": 0.9, "ncc_initial": 0.5},
        {"at": 1, "to": 0, "ncc": 0.7, "ncc_initial": 0.3},
    ]

    summary = aggregate.similarity_summary(results)

    assert summary["ncc"] == pytest.approx(0.8)
    assert summary["ncc_initial"] == pytest.approx(0.4)
    assert aggregate.similarity_summary(None) == {"ncc": None, "ncc_initial": None}


def test_consistency_summary_averages_entries_and_tolerates_missing():
    results = {
        "inverse": [{"mean_mm": 1.0, "p95_mm": 2.0}, {"mean_mm": 3.0, "p95_mm": 4.0}],
        "transitivity": [],
    }

    summary = aggregate.consistency_summary(results)

    assert summary["inverse_mean_mm"] == 2.0
    assert summary["inverse_p95_mm"] == 3.0
    assert summary["transitivity_mean_mm"] is None
    assert aggregate.consistency_summary(None)["inverse_mean_mm"] is None
