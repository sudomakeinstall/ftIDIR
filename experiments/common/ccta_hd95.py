"""Reading the HD95 of the held-out cardiac CTA runs of
experiments/common/ccta_runs.py in its groups, for
experiments/figures/ccta_results.py: the ED labels carried to ES directly
(surface.json of ftidir-surface), tracked forward and in reverse
(label_tracking_surface.json of ftidir-surface --tracked) and directly to every
other frame, mean over structures, with each group's HD95 before registration.
"""

# System
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.tables.ccta_structures as ccta_structures_table
from ftidir import config, labels


def direct_hd95(pair: pl.Path) -> float:
    return dirlab_runs.read_json(pair / "surface.json")["hd95_target_to_source"]["mean"]


def run_values(run: pl.Path, es: int, frame_count: int) -> list[float] | None:
    """HD95 of each group, the tracked groups NaN until
    label_tracking_surface.json exists; None until every surface.json does."""
    pairs = {frame: run / f"pair_0_{frame}" for frame in range(1, frame_count)}
    if not all((pair / "surface.json").exists() for pair in pairs.values()):
        return None
    tracked = ccta_structures_table.tracked_scores(run, es) or {}
    others = [direct_hd95(pair) for frame, pair in pairs.items() if frame != es]
    return [
        direct_hd95(pairs[es]),
        *(tracked.get(f"hd95-{r}", [np.nan])[-1] for r in ["forward", "reverse"]),
        float(np.mean(others)),
    ]


def unregistered_values(seq_io: config.SequenceIOConfig, es: int, frame_count: int):
    """HD95 of the ED labels on ES and, averaged, on every other frame as they
    are."""
    names = labels.read_label_names(config.evaluated_names(seq_io))
    ed = labels.read_labels(config.frame_path(seq_io.labels, 0))

    def hd95(frame: int) -> float:
        found = labels.read_labels(config.frame_path(seq_io.labels, frame))
        surface = labels.surface_metrics(
            ed.array, found.array, found.voxel_size_zyx, names
        )
        return surface["hd95"]["mean"]

    direct = hd95(es)
    others = [hd95(frame) for frame in range(1, frame_count) if frame != es]
    return [direct, direct, direct, float(np.mean(others))]


def collect(manifest: pl.Path) -> tuple[dict, np.ndarray, int, int]:
    """Tables of each group's HD95 (rows, then empty folding and time rows)
    by subject (columns) per method label, over the subjects every method has
    finished, the mean HD95 before registration, those subjects' count and
    the number listed."""
    listed = ccta_runs.read_subjects(manifest)
    found = {label: [] for label, *_ in design.METHODS}
    reference = []
    for subject in listed:
        runs = {
            label: run_values(subject.run(run), subject.es, subject.frame_count)
            for label, run, _ in design.METHODS
        }
        if any(values is None for values in runs.values()):
            continue
        for label, values in runs.items():
            found[label].append([*values, np.nan, np.nan])
        reference.append(
            unregistered_values(subject.seq_io, subject.es, subject.frame_count)
        )
    tables = {label: np.array(rows).T for label, rows in found.items()}
    return tables, np.mean(reference, 0), len(reference), len(listed)
