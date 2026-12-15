"""Reading the DIR-Lab runs of configs/dirlab_greedy.toml,
configs/dirlab_tuning.toml and configs/dirlab_study.toml: each run's landmark
errors and training time per case, shared by the figures. A pairwise method's
time is its median time per pair times design.pairs_charged.
"""

# System
import json
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.paper_style as paper_style
from ftidir.cli import consistency as consistency_cli

# T50 is left out of the sampled landmarks: the extreme landmarks evaluate it
SAMPLED_PAIRS = [f"pair_0_{frame}" for frame in range(1, 5)]
# ftidir-consistency outputs of the landmarks tracked each way, read from each
# run's own inference (consistency_cli.own_path)
TRACKING = {"forward": "tracking", "reverse": "tracking_reverse"}


def read_json(path: pl.Path) -> dict:
    return json.loads(path.read_text())


def run_values(case_dir: pl.Path, method: str, pair: str = "pair_0_5") -> dict | None:
    """Extreme landmark error of T00 -> T50, sampled over T00 -> T10..T40, training
    seconds (per pair for pairwise runs) and, once ftidir-consistency has run,
    the extreme landmarks tracked frame by frame to T50 forward and in reverse
    (by the network alone, so only for the run's own inference) and the
    percentage of mask voxels folded, averaged over the directions of
    folding.json; None if unfinished."""
    run = case_dir / method
    paths = [run / pair / "metrics.json"] + [
        run / name / "metrics.json" for name in SAMPLED_PAIRS
    ]
    if not all(path.exists() for path in paths):
        return None
    extreme = read_json(paths[0])
    run_metrics = run / "metrics.json"
    seconds = (
        read_json(run_metrics)["train_seconds"]
        if run_metrics.exists()
        else extreme.get("train_seconds")
    )
    if seconds is None:
        return None
    values = {
        "extreme": extreme["landmarks_extreme_error_target_to_source_mm"],
        "sampled": np.mean(
            [
                read_json(p)["landmarks_sampled_error_target_to_source_mm"]
                for p in paths[1:]
            ]
        ),
        "seconds": seconds,
    }
    for key, name in TRACKING.items():
        path = consistency_cli.own_path(run, name)
        if path.exists() and pair == "pair_0_5":
            rows = read_json(path)["extreme"]["0"]
            values[key] = next(r["tracked_mm"] for r in rows if r["frame"] == 5)
    folding = consistency_cli.own_path(run, "folding")
    if folding.exists():
        directions = read_json(folding)
        values["folded"] = 100 * np.mean([d["folded_fraction"] for d in directions])
    return values


def pair_seconds(run: pl.Path) -> float:
    """Median training time of a pairwise run's pairs."""
    return float(
        np.median(
            [
                read_json(path)["train_seconds"]
                for path in run.glob("pair_*/metrics.json")
            ]
        )
    )


def pair_mean(run: pl.Path, last: int, key: str) -> float:
    """Mean of key in folding.json over both directions of the pairs from
    frame 0 to frames 1..last, which every method registers; NaN without
    folding.json."""
    path = consistency_cli.own_path(run, "folding")
    if not path.exists():
        return np.nan
    pairs = {frozenset((0, frame)) for frame in range(1, last + 1)}
    found = [d[key] for d in read_json(path) if frozenset((d["at"], d["to"])) in pairs]
    return float(np.mean(found))


def pair_folding(run: pl.Path, last: int) -> float:
    """Percentage of mask voxels folded, as pair_mean."""
    return 100 * pair_mean(run, last, "folded_fraction")


def case_folders(dirlab_dir: pl.Path) -> list[pl.Path]:
    """The case<N> folders of a dataset's runs, by case number."""
    return sorted(dirlab_dir.glob("case*"), key=lambda d: int(d.name[4:]))


def case_table(dirlab_dir: pl.Path, run: str, pairwise: bool) -> np.ndarray:
    """Each landmark set's error, the folded percentage of
    pair_folding to every phase and the training time (rows) for each case
    (columns)."""
    case_dirs = case_folders(dirlab_dir)
    rows = [run_values(d, run) for d in case_dirs]
    missing = [d.name for d, row in zip(case_dirs, rows, strict=True) if not row]
    if missing:
        raise SystemExit(f"{run} unfinished for {', '.join(missing)}")
    seconds = [
        design.pairs_charged(design.PHASES) * pair_seconds(d / run)
        if pairwise
        else row["seconds"]
        for d, row in zip(case_dirs, rows, strict=True)
    ]
    folded = [pair_folding(d / run, design.PHASES - 1) for d in case_dirs]
    return np.array(
        [[row[key] for row in rows] for key in design.KEYS] + [folded, seconds]
    )


def label_point(ax, text, xy, offset=(2.5, 2), color=paper_style.INK, **kwargs):
    ax.annotate(
        text,
        xy,
        xytext=offset,
        textcoords="offset points",
        fontsize=5.5,
        color=color,
        **kwargs,
    )
