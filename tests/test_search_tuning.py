# Third Party
import numpy as np
import pytest

# Internal
import experiments.search.tuning as tuning_search


def cell(seconds: float, error: float = 1.0, folded: float = 0.0) -> np.ndarray:
    keys = len(tuning_search.design.KEYS)
    values = np.full((keys + 2, 10), error)
    values[-2], values[-1] = seconds, folded
    return values


SELECTED = cell(50.0)


def chosen(cells, incoming=None):
    return tuning_search.pick(cells, SELECTED, incoming)[0]


def test_change_counts_settings():
    assert tuning_search.change("cycle_3e-2") == (1, 0.0, 0.03)
    assert tuning_search.change("cycle_3e-1_ramp_lr3e-4_steps5k") == (4, 3e-4, 0.3)
    assert tuning_search.change("cycle_1e-1_lr5e-4_steps5k_2x256_omega64")[0] == 6


def test_tie_prefers_the_smallest_change():
    cells = {"cycle_3e-1_ramp": cell(80.0), "cycle_3e-2": cell(80.5)}
    assert chosen(cells) == "cycle_3e-2"


def test_tie_keeps_the_incoming_pick():
    cells = {"cycle_3e-1_ramp": cell(80.5), "cycle_3e-2": cell(80.0)}
    assert chosen(cells, "cycle_3e-1_ramp") == "cycle_3e-1_ramp"


def test_faster_by_more_than_a_tie_wins():
    cells = {"cycle_3e-1_ramp": cell(80.0), "cycle_3e-2": cell(82.0)}
    assert chosen(cells, "cycle_3e-2") == "cycle_3e-1_ramp"


def test_meaningfully_better_cell_replaces_a_tied_pick():
    cells = {"cycle_3e-1_ramp": cell(80.0, 0.9), "cycle_3e-2": cell(80.5)}
    assert chosen(cells) == "cycle_3e-1_ramp"


def test_tied_excludes_slower_infeasible_and_beaten_cells():
    cells = {
        "cycle_3e-2": cell(80.0),
        "cycle_1e-1": cell(80.5),
        "cycle_3e-1_ramp": cell(82.0),
        "cycle_1e-2": cell(80.0, folded=1.0),
    }
    pick, scored = tuning_search.pick(cells, SELECTED)
    assert tuning_search.tied(cells, SELECTED, pick, scored) == [
        "cycle_3e-2",
        "cycle_1e-1",
    ]


@pytest.mark.parametrize("argv", [["--help"], [], ["--score"], ["a", "b"]])
def test_unknown_arguments_run_nothing(argv):
    with pytest.raises(SystemExit):
        tuning_search.main(argv)


def test_taylor_order_kept_only_if_it_improves_without_worse_extreme():
    tuning = tuning_search.Tuning.__new__(tuning_search.Tuning)
    tuning.reference = SELECTED
    pick = cell(40.0)
    assert tuning_search.taylor_order_decision(tuning, pick, cell(40.0, 0.9))[
        "improves"
    ]
    assert not tuning_search.taylor_order_decision(tuning, pick, cell(40.0, 0.99))[
        "improves"
    ]
    assert not tuning_search.taylor_order_decision(
        tuning, pick, cell(40.0, 0.9, folded=1.0)
    )["improves"]
