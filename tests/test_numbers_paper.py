# System
import pathlib as pl

# Third Party
import itk
import numpy as np

# Internal
import experiments.numbers.paper as paper_numbers


def test_significant_keeps_zeros_and_avoids_exponents():
    assert paper_numbers.significant(0.011) == "0.011"
    assert paper_numbers.significant(0.00334) == "0.0033"
    assert paper_numbers.significant(0.1) == "0.10"
    assert paper_numbers.significant(0.000012) == "0.000012"
    assert paper_numbers.significant(12.3) == "12"
    assert paper_numbers.significant(0.0997) == "0.10"
    assert paper_numbers.significant(9.96) == "10"
    assert paper_numbers.significant(0.3) == "0.30"
    assert paper_numbers.significant(1146) == "1100"


def test_percent_keeps_two_figures_without_exponents():
    assert paper_numbers.percent(0.0028) == "0.0028\\%"
    assert paper_numbers.percent(0.24) == "0.24\\%"
    assert paper_numbers.percent(1.0) == "1.0\\%"
    assert paper_numbers.percent(0.0) == "0\\%"


def test_duration_picks_unit():
    assert paper_numbers.duration(28.4) == "28\\,s"
    assert paper_numbers.duration(1146) == "19\\,min"
    assert paper_numbers.duration(3 * 3600) == "3.0\\,h"


def test_method_values():
    rows = len(paper_numbers.KEYS) + 2

    def table(value, seconds):
        found = np.full((rows, 2), value)
        found[paper_numbers.SECONDS] = seconds
        found[paper_numbers.KEYS.index("sampled")] = np.nan
        return found

    tables = {
        "ftIDIR": table(0.5, 30.0),
        "Temporal-IDIR": table(1.0, 1200.0),
        paper_numbers.design.TEMPORAL_NO_CHAIN: table(1.0, 300.0),
    }
    values = paper_numbers.method_values("x", tables, 2)
    assert values["x/ftidir/extreme"] == "0.50"
    assert "x/ftidir/sampled" not in values
    assert values["x/temporal/folded-worst"] == "1.0\\%"
    assert values["x/temporal/time"] == "20\\,min"
    assert values["x/speedup"] == "40"
    assert values["x/speedup-no-chain"] == "10.0"
    assert values["x/chain-cost"] == "4.0"


def test_definitions():
    text = paper_numbers.definitions({"a/b": "1\\,s"}, ["% note"])
    assert text.splitlines()[1:] == ["% note", "\\defvalue{a/b}{1\\,s}"]


def test_hd95_marks():
    rng = np.random.default_rng(0)
    ftidir = rng.normal(3, 0.1, 7)

    def subjects(values):
        return {f"s{i}": {"hd95": [np.nan, v]} for i, v in enumerate(values)}

    found = {
        "ftIDIR": subjects(ftidir),
        "Far": subjects(ftidir + 2 + rng.normal(0, 0.1, 7)),
        "Near": subjects(ftidir + rng.normal(0, 0.1, 7)),
    }
    marks = paper_numbers.hd95_marks(found, ["Far", "Near"])
    assert bool(marks["Far"][0]) and not bool(marks["Near"][0])


def test_drift_values_take_the_median_last_step_per_start():
    def drift(start: str, last: float) -> tuple[dict, str]:
        rows = [{"step": s, "mean_mm": v} for s, v in [(1, 0.0), (2, 0.1), (3, last)]]
        return {start: rows}, start

    found = {
        "ftIDIR": {
            "ED": [drift("0", v) for v in [0.3, 0.4, 0.9]],
            "ES": [drift("7", 2.0)],
        }
    }
    values = paper_numbers.drift_values(found)
    assert values == {"ccta/ftidir/drift-ed": "0.4", "ccta/ftidir/drift-es": "2.0"}


def write_4d(path: pl.Path, slices: int, spacing: list[float]):
    image = itk.image_from_array(np.zeros((2, slices, 3, 3), dtype=np.float32))
    image.SetSpacing(spacing)
    itk.imwrite(image, str(path))
    return path


def test_geometry_values_spans_images(tmp_path: pl.Path):
    paths = [
        write_4d(tmp_path / "a.nii.gz", 59, [0.30, 0.30, 2.0, 1.0]),
        write_4d(tmp_path / "b.nii.gz", 86, [0.45, 0.45, 2.0, 1.0]),
    ]
    assert paper_numbers.geometry_values("ccta", paths) == {
        "ccta/pixel-mm": "0.30--0.45",
        "ccta/slice-mm": "2",
        "ccta/slices": "59--86",
        "ccta/extent-mm": "118--172",
    }


def test_label_stability_spans_subjects():
    tb = [np.array([9.0, 11.0]), np.array([10.0, 10.0])]
    myo = [np.array([100.0, 104.0]), np.array([100.0, 98.0])]

    found = paper_numbers.label_stability(tb, myo, [(0, 1), (0, 1)])

    assert found == {
        "ccta/tb-cv": "0--10",
        "ccta/myo-cv": "2.0",
        "ccta/myo-edes": "2.0--4.0",
        "ccta/myo-edes-median": "3.0",
    }
