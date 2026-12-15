# Internal
import experiments.figures.cycle_drift as cycle_drift


def entries(values):
    return [
        {"step": step, "mean_mm": value} for step, value in enumerate(values, start=1)
    ]


def test_curves_drop_the_direct_step_and_read_each_subjects_start():
    first = {"0": entries([0, 1, 2]), "7": entries([0, 5, 6])}
    second = {"0": entries([0, 3, 4]), "8": entries([0, 7, 8])}

    steps, values = cycle_drift.curves([(first, "7"), (second, "8")])

    assert steps.tolist() == [2, 3]
    assert values.tolist() == [[5, 6], [7, 8]]
