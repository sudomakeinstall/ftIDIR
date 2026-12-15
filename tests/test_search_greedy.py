# System

# Third Party
import tomlkit as tk

# Internal
import experiments.search.greedy as greedy_search
import tests.helpers as helpers

MANIFEST = helpers.REPO / greedy_search.TEMPLATE


def recorded_runs() -> dict[str, list[str]]:
    """Each run of the committed selection manifest and its overrides."""
    study = tk.parse(MANIFEST.read_text()).unwrap()
    return {m["name"]: m.get("overrides", []) for m in study["methods"]}


def test_features_are_the_candidates():
    assert set(greedy_search.FEATURES) == set(greedy_search.CANDIDATES)


def test_features_match_the_recorded_first_step():
    runs = recorded_runs()
    for name, overrides in greedy_search.FEATURES.items():
        assert runs[f"ft_{name}"] == overrides


def test_template_regenerates_the_recorded_manifest():
    text = MANIFEST.read_text()
    assert greedy_search.manifest_text(text, recorded_runs()) == text
