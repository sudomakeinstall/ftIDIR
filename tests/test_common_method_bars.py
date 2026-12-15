# Third Party
import numpy as np
import pytest
import scipy.stats

# Internal
import experiments.common.method_bars as method_bars


def test_holm_matches_hand_computed_values():
    p_values = np.array([[0.01, 0.04], [0.03, 0.005]])
    expected = np.array([[0.03, 0.06], [0.06, 0.02]])
    np.testing.assert_allclose(method_bars.holm(p_values), expected)


def test_holm_is_capped_at_one():
    assert method_bars.holm(np.array([0.6, 0.9])).max() == 1


def test_significant_marks_only_consistent_differences():
    rng = np.random.default_rng(0)
    base = rng.normal(1, 0.2, (2, 10))
    shifted = base + np.array([[0.5], [0.0]]) + rng.normal(0, 0.01, (2, 10))
    found = method_bars.significant({"a": base, "ftidir": shifted})
    np.testing.assert_array_equal(found, [[True, False]])


def test_significant_adjusts_within_each_column():
    rng = np.random.default_rng(4)
    ftidir = rng.normal(1, 0.2, (2, 10))
    tables = {
        name: ftidir + shift + rng.normal(0, 0.1, (2, 10))
        for name, shift in [("a", 0.08), ("b", 0.1), ("c", 0.0)]
    }
    tables["ftidir"] = ftidir
    p_values = np.array(
        [
            [scipy.stats.ttest_rel(ftidir[k], tables[b][k]).pvalue for k in range(2)]
            for b in "abc"
        ]
    )
    expected = np.stack([method_bars.holm(c) for c in p_values.T], 1) < 0.05
    np.testing.assert_array_equal(method_bars.significant(tables), expected)
    assert (expected != (method_bars.holm(p_values) < 0.05)).any()


def test_significant_skips_missing_cases():
    rng = np.random.default_rng(0)
    ftidir = rng.normal(1, 0.2, (1, 6))
    other = ftidir + 0.5 + rng.normal(0, 0.01, (1, 6))
    ftidir[0, 3:] = np.nan
    other[0, 3:] = np.nan
    assert method_bars.significant({"a": other, "ftidir": ftidir})[0, 0]


@pytest.mark.filterwarnings("ignore:Mean of empty slice", "ignore:Degrees of freedom")
def test_draw_errors_notes_a_group_without_values():
    # Third Party
    import matplotlib.pyplot as plt

    table = np.array([[1.0, 1.2], [np.nan, np.nan], [0.1, 0.1], [30.0, 30.0]])
    fig, ax = plt.subplots()
    method_bars.draw_errors(ax, [("a", "k")], {"a": table}, {}, 3.0, 1, "Error")
    notes = [text for text in ax.texts if "Landmarks" in text.get_text()]
    assert [note.get_position()[0] for note in notes] == [1]
    assert ax.get_xlim() == (-0.5, 1.5)
    plt.close(fig)


def test_tick_labels_add_inhalation_only_when_asked():
    assert len(method_bars.tick_labels()) == 4
    assert method_bars.tick_labels(inhalation=True)[-1] == "Inhalation"


def test_time_label_writes_a_pairwise_time_as_pairs_times_the_pair_time():
    assert method_bars.time_label("ccIDIR", 659.0, 17) == (
        "659 $\\approx$ 17 $\\times$ 39"
    )
    assert method_bars.time_label("ftIDIR", 41.2, 17) == "41"
