# System
import json

# Third Party
import numpy as np
import pytest

# Internal
import experiments.tables.ccta_structures as structures_table

COLUMNS = structures_table.COLUMNS


def uniform(value: float) -> dict:
    return {name: value for name in COLUMNS}


def test_scores_follow_the_columns_with_nan_for_missing_structures():
    values = uniform(0.8) | {"LV": None}
    del values["RV"]

    found = structures_table.scores(values)

    assert len(found) == len(COLUMNS)
    assert np.isnan(found[COLUMNS.index("LV")])
    assert np.isnan(found[COLUMNS.index("RV")])
    assert found[COLUMNS.index("Myo")] == 0.8


def test_run_scores_wait_for_surface_distances(tmp_path):
    metrics = {"dice_target_to_source": uniform(0.9), "dice_initial": uniform(0.5)}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))

    assert structures_table.run_scores(tmp_path) is None

    (tmp_path / "surface.json").write_text(
        json.dumps({"hd95_target_to_source": uniform(2.0)})
    )
    found = structures_table.run_scores(tmp_path)

    assert found["dice"] == [0.9] * len(COLUMNS)
    assert found["hd95"] == [2.0] * len(COLUMNS)


def test_tracked_scores_read_both_routes_to_es(tmp_path):
    assert structures_table.tracked_scores(tmp_path, 7) is None

    routes = {
        "direct": {"hd95": uniform(1.0)},
        "forward": {"hd95": uniform(2.0)},
        "reverse": {"hd95": uniform(3.0)},
    }
    found = {"0_7": routes, "7_0": routes}
    (tmp_path / "label_tracking_surface.json").write_text(json.dumps(found))

    assert structures_table.tracked_scores(tmp_path, 7) == {
        "hd95-forward": [2.0] * len(COLUMNS),
        "hd95-reverse": [3.0] * len(COLUMNS),
    }


def test_means_ignore_structures_a_subject_lacks():
    found = {
        "ftIDIR": {
            "a": {"dice": [0.8, np.nan], "hd95": [2.0, 4.0]},
            "b": {"dice": [0.6, 0.9], "hd95": [4.0, 6.0]},
        }
    }

    rows = structures_table.means(found)

    assert rows["ftIDIR"]["dice"] == pytest.approx([0.7, 0.9])
    assert rows["ftIDIR"]["hd95"] == pytest.approx([3.0, 5.0])


def test_cells_bold_the_best_method_but_not_unregistered():
    rows = {
        structures_table.UNREGISTERED: {"hd95": [1.0] * len(COLUMNS)},
        "ftIDIR": {"hd95": [2.0] * len(COLUMNS)},
        "IDIR": {"hd95": [3.0] * len(COLUMNS)},
    }

    found = structures_table.cells(rows, "hd95", 2, higher=False)

    assert found[structures_table.UNREGISTERED][0] == "1.00"
    assert found["ftIDIR"][0] == r"\textbf{2.00}"
    assert found["IDIR"][0] == "3.00"


def test_table_has_a_row_per_label_and_metric():
    rows = {
        label: {"dice": [0.8] * len(COLUMNS), "hd95": [2.0] * len(COLUMNS)}
        for label in [structures_table.UNREGISTERED, "ftIDIR", "IDIR"]
    }

    text = structures_table.table(rows)

    assert text.count("ftIDIR (Ours) &") == 2
    assert r"\emph{Dice}" in text and r"\emph{HD95 (mm)}" in text
    assert text.count(r"\cmidrule") == 2
