# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.tables.landmarks as landmarks_table


def test_cell():
    assert landmarks_table.cell(np.array([1.0, 2.0, np.nan]), True) == (
        "1.50 $\\pm$ 0.71$^*$"
    )
    assert landmarks_table.cell(np.array([np.nan]), False) == "--"


def test_rows_pad_missing_sets_and_mark_baselines():
    four_sets = np.ones((4 + 2, 3))
    tables = {label: four_sets for label in design.SHOWN}
    found = {"IDIR": np.array([True, False, False, False])}
    lines = landmarks_table.rows(tables, found)
    assert len(lines) == len(design.SHOWN)
    assert lines[0].startswith("IDIR & 1.00 $\\pm$ 0.00$^*$ & 1.00 $\\pm$ 0.00 &")
    assert lines[0].endswith("& -- \\\\")
    assert lines[-1].startswith("ftIDIR (Ours) & ")
