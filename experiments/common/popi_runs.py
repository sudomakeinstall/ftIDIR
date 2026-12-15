"""Reading the POPI runs of the methods of experiments/common/design.py
(configs/popi_study.toml), held out from every choice made on DIR-Lab, seed 42
each, for the bars of experiments/common/method_bars.py grouped by landmark
set: the extreme landmarks registered from inspiration to expiration (phase 60
in case 1, 50 otherwise) and tracked frame by frame to it forward and in
reverse, and the sampled landmarks registered from inspiration to each phase
between and to each phase after (inhalation; cases 1-3 only). A pairwise
method's time is its median time per pair times design.pairs_charged. Cases
missing a run are left out with a draft note.
"""

# System
import json
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.method_bars as method_bars
from ftidir.cli import consistency as consistency_cli

CASES = [f"case{i}" for i in range(1, 7)]
EXPIRATION = {"case1": 6}
DEFAULT_EXPIRATION = 5


def tracked_error(path: pl.Path, frame: int) -> float:
    rows = json.loads(path.read_text())["extreme"]["0"]
    return next(row["tracked_mm"] for row in rows if row["frame"] == frame)


def run_values(run: pl.Path, expiration: int, pairwise: bool) -> dict | None:
    """Each landmark set's error and the training time of a case's run, the
    sampled and inhalation sets only where the case has them; None if
    unfinished."""
    extreme_path = run / f"pair_0_{expiration}" / "metrics.json"
    if not extreme_path.exists():
        return None
    tracking = {
        key: consistency_cli.own_path(run, name)
        for key, name in dirlab_runs.TRACKING.items()
    }
    if not all(p.exists() for p in tracking.values()):
        return None
    extreme = dirlab_runs.read_json(extreme_path)
    values = {
        "extreme": extreme["landmarks_extreme_error_target_to_source_mm"],
        "seconds": design.pairs_charged(design.PHASES) * dirlab_runs.pair_seconds(run)
        if pairwise
        else dirlab_runs.read_json(run / "metrics.json")["train_seconds"],
    }
    for key, path in tracking.items():
        values[key] = tracked_error(path, expiration)
    values["folded"] = dirlab_runs.pair_folding(run, design.PHASES - 1)
    for key, frames in [
        ("sampled", range(1, expiration)),
        ("inhalation", range(expiration + 1, design.PHASES)),
    ]:
        found = sampled_error(run, frames)
        if found is not None:
            values[key] = found
    return values


def sampled_error(run: pl.Path, frames) -> float | None:
    """Mean error of the sampled landmarks registered from frame 0 to each
    of frames; None unless every pair has it."""
    paths = [run / f"pair_0_{frame}" / "metrics.json" for frame in frames]
    errors = [
        dirlab_runs.read_json(path).get("landmarks_sampled_error_target_to_source_mm")
        for path in paths
        if path.exists()
    ]
    if len(errors) < len(paths) or None in errors:
        return None
    return float(np.mean(errors))


def collect(popi_dir: pl.Path) -> tuple[dict, list[str]]:
    """Values by method label then case, over the cases every method has
    finished, and those cases."""
    values = {
        label: {
            case: run_values(
                popi_dir / case / run,
                EXPIRATION.get(case, DEFAULT_EXPIRATION),
                pairwise,
            )
            for case in CASES
        }
        for label, run, pairwise in design.METHODS
    }
    cases = [case for case in CASES if all(found[case] for found in values.values())]
    return values, cases


def case_table(found: dict, cases: list[str]) -> np.ndarray:
    """Each landmark set's error, the folded percentage and the training time
    (rows) for each case (columns), NaN where a case lacks a value."""
    keys = design.LUNG_KEYS + ["folded", "seconds"]
    return np.array([[found[case].get(key, np.nan) for case in cases] for key in keys])


def row(popi_dir: pl.Path) -> tuple:
    """Methods (label, colour), their tables, the baselines differing from
    ftIDIR and the landmark sets' tick labels, over the cases every method has
    finished, and the panel title, which notes any case left out."""
    values, cases = collect(popi_dir)
    tables = {label: case_table(found, cases) for label, found in values.items()}
    methods = [(label, design.COLORS[label]) for label in design.SHOWN]
    found = method_bars.marks(tables, design.FTIDIR, design.BASELINES)
    labels = method_bars.tick_labels(inhalation=True)
    title = "Held-Out Dataset (POPI)"
    if len(cases) < len(CASES):
        title += f" (Draft: {len(cases)} of {len(CASES)} Cases)"
    return title, methods, tables, found, labels
