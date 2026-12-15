# Internal
import experiments.common.design as design


def test_pairs_charged_counts_the_first_frame_to_every_other_and_the_cycle():
    assert design.pairs_charged(20) == 19 + 18
    assert design.pairs_charged(10) == 17


def test_seed_runs_name_the_base_and_each_selection():
    assert design.seed_runs([]) == [
        "ft_base_seed42",
        "ft_base_seed43",
        "ft_base_seed44",
    ]
    assert design.seed_runs(["a"]) == ["ft_a", "ft_a_seed43", "ft_a_seed44"]


def test_every_method_has_a_colour_and_only_baselines_are_hatched():
    assert set(design.COLORS) == set(design.RUNS)
    assert set(design.HATCHED) <= set(design.BASELINES)
    assert design.PAIRWISE == ["IDIR", design.IDIR_JACOBIAN, "ccIDIR"]
