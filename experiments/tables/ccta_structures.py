"""Per-structure Dice and HD95 of the ED labels registered directly to ES on
the held-out cardiac CTA subjects, for the methods of
experiments/common/ccta_runs.py and before registration: the mean over subjects
of metrics.json and surface.json (ftidir-surface) of each run's ED -> ES pair,
as a LaTeX tabular with the best method of each column in bold. Also collects
the HD95 of the ED labels tracked to ES through each consecutive frame, forward
and in reverse (label_tracking_surface.json of ftidir-surface --tracked), for
experiments/numbers/paper.py.

Usage: uv run python -m experiments.tables.ccta_structures <manifest> <out.tex>
"""

# System
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
from ftidir import config, labels
from ftidir.cli import consistency as consistency_cli

STRUCTURES = ["LV", "RV", "LA", "RA", "Myo", "Root"]
COLUMNS = STRUCTURES + ["mean"]
TRACKED = ["forward", "reverse"]
UNREGISTERED = "Unregistered"


def scores(values: dict) -> list[float]:
    return [np.nan if values.get(name) is None else values[name] for name in COLUMNS]


def run_scores(pair: pl.Path) -> dict | None:
    """Dice and HD95 per column of the ED labels warped onto ES, None until
    surface.json exists."""
    surface = pair / "surface.json"
    if not surface.exists():
        return None
    metrics = dirlab_runs.read_json(pair / "metrics.json")
    return {
        "dice": scores(metrics["dice_target_to_source"]),
        "hd95": scores(dirlab_runs.read_json(surface)["hd95_target_to_source"]),
    }


def tracked_scores(run: pl.Path, es: int) -> dict | None:
    """HD95 per column of the ED labels tracked to ES forward and in reverse,
    None until label_tracking_surface.json exists."""
    path = consistency_cli.own_path(run, "label_tracking_surface")
    if not path.exists():
        return None
    routes = dirlab_runs.read_json(path)[f"0_{es}"]
    return {f"hd95-{r}": scores(routes[r]["hd95"]) for r in TRACKED}


def unregistered_scores(pair: pl.Path, seq_io: config.SequenceIOConfig, es: int):
    """Dice and HD95 per column of the ED labels on ES as they are."""
    ed_labels, es_labels = (
        labels.read_labels(config.frame_path(seq_io.labels, frame)) for frame in [0, es]
    )
    names = labels.read_label_names(config.evaluated_names(seq_io))
    surface = labels.surface_metrics(
        ed_labels.array, es_labels.array, es_labels.voxel_size_zyx, names
    )
    return {
        "dice": scores(dirlab_runs.read_json(pair / "metrics.json")["dice_initial"]),
        "hd95": scores(surface["hd95"]),
    }


def collect(manifest: pl.Path) -> tuple[dict, int, int]:
    """Scores by row label (Unregistered first, then each method) then
    subject, over the subjects every method has finished, those subjects'
    count and the number listed."""
    listed = ccta_runs.read_subjects(manifest)
    found = {UNREGISTERED: {}} | {label: {} for label, *_ in design.METHODS}
    for subject in listed:
        es = subject.es
        runs = {}
        for label, run, _ in design.METHODS:
            pair = subject.run(run) / f"pair_0_{es}"
            direct, tracked = run_scores(pair), tracked_scores(pair.parent, es)
            runs[label] = (
                None if direct is None or tracked is None else direct | tracked
            )
        if any(score is None for score in runs.values()):
            continue
        for label, score in runs.items():
            found[label][subject.name] = score
        unregistered = unregistered_scores(pair, subject.seq_io, es)
        found[UNREGISTERED][subject.name] = unregistered | {
            f"hd95-{r}": unregistered["hd95"] for r in TRACKED
        }
    return found, len(found[UNREGISTERED]), len(listed)


def means(found: dict) -> dict:
    """Each row's mean over subjects per metric and column, ignoring
    structures a subject lacks."""
    return {
        label: {
            metric: np.nanmean([s[metric] for s in by_subject.values()], axis=0)
            for metric in next(iter(by_subject.values()))
        }
        for label, by_subject in found.items()
    }


def cells(rows: dict, metric: str, digits: int, higher: bool) -> dict:
    """Each row's values formatted to digits, the methods' best of each
    column at that precision in bold."""
    formatted = {
        label: [f"{v:.{digits}f}" for v in row[metric]] for label, row in rows.items()
    }
    methods = [label for label in rows if label != UNREGISTERED]
    for column in range(len(COLUMNS)):
        values = [float(formatted[label][column]) for label in methods]
        best = max(values) if higher else min(values)
        for label, value in zip(methods, values, strict=True):
            if value == best:
                formatted[label][column] = rf"\textbf{{{formatted[label][column]}}}"
    return formatted


def table(rows: dict) -> str:
    width = len(COLUMNS) + 1
    lines = [
        rf"\begin{{tabular}}{{l{'r' * len(COLUMNS)}}}",
        r"\toprule",
        "Method & " + " & ".join(STRUCTURES) + r" & Mean \\",
    ]
    for metric, header, digits, higher in [
        ("dice", "Dice", 3, True),
        ("hd95", "HD95 (mm)", 2, False),
    ]:
        lines += [r"\midrule", rf"\multicolumn{{{width}}}{{l}}{{\emph{{{header}}}}} \\"]
        for label, row in cells(rows, metric, digits, higher).items():
            lines.append(f"{design.display(label)} & {' & '.join(row)} \\\\")
            if label == UNREGISTERED:
                lines.append(rf"\cmidrule(l){{1-{width}}}")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    found, count, total = collect(pl.Path(argv[0]))
    if count < total:
        print(f"Draft: {count} of {total} subjects")
    rows = means(found)
    shown = [UNREGISTERED, *design.SHOWN]
    pl.Path(argv[1]).write_text(table({label: rows[label] for label in shown}))


if __name__ == "__main__":
    main()
