"""Reading the held-out cardiac CTA runs of the methods of
experiments/common/design.py (configs/private/ccta_heldout_unmasked_eval.toml),
seed 42 each, for the bars of experiments/common/method_bars.py grouped as the
landmark sets are: the mean Dice over structures of the ED labels carried to
ES directly, through each consecutive frame forward and in reverse
(label_tracking.json of ftidir-consistency), and directly to every frame but
ED and ES. A pairwise method's time is its median time per pair times
design.pairs_charged. Subjects missing a run are left out with a draft
note.
"""

# System
import dataclasses
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.method_bars as method_bars
from ftidir import config, io
from ftidir.cli import consistency as consistency_cli

FRAMES = 20
TICK_LABELS = ["Direct", "Tracked\nForward", "Tracked\nReverse", "Other\nPhases"]


@dataclasses.dataclass(frozen=True)
class Subject:
    """A subject of a cardiac CTA manifest: its sequence's inputs and run
    folder, its ES frame (the reference frame other than ED, frame 0) and its
    frame count."""

    name: str
    seq_io: config.SequenceIOConfig
    es: int
    frame_count: int

    def run(self, name: str) -> pl.Path:
        return self.seq_io.out_dir.expanduser() / name


def read_subjects(manifest: pl.Path) -> list[Subject]:
    study = config.load_study(manifest)
    found = []
    for subject in study.subjects:
        seq_io = study.subject_io(subject, study.methods[0], [])
        es = next(frame for frame in subject.reference_frames if frame != 0)
        found.append(Subject(subject.name, seq_io, es, io.frame_count(seq_io.img)))
    return found


def mean_dice(metrics: dict, key: str, frames: list[int]) -> float:
    return float(np.mean([metrics[frame][key]["mean"] for frame in frames]))


def run_values(run: pl.Path, es: int, frame_count: int, pairwise: bool) -> dict | None:
    """Each group's Dice, the folded percentage and the training time of a
    subject's run, the tracked groups only once label_tracking.json exists,
    and the Dice of each group before registration; None if unfinished."""
    paths = {
        frame: run / f"pair_0_{frame}" / "metrics.json"
        for frame in range(1, frame_count)
    }
    if not all(path.exists() for path in paths.values()):
        return None
    metrics = {frame: dirlab_runs.read_json(path) for frame, path in paths.items()}
    others = [frame for frame in metrics if frame != es]
    direct = mean_dice(metrics, "dice_initial", [es])
    values = {
        "extreme": mean_dice(metrics, "dice_target_to_source", [es]),
        "sampled": mean_dice(metrics, "dice_target_to_source", others),
        "unregistered": {
            "extreme": direct,
            "forward": direct,
            "reverse": direct,
            "sampled": mean_dice(metrics, "dice_initial", others),
        },
        "folded": dirlab_runs.pair_folding(run, frame_count - 1),
        "seconds": design.pairs_charged(frame_count) * dirlab_runs.pair_seconds(run)
        if pairwise
        else dirlab_runs.read_json(run / "metrics.json")["train_seconds"],
    }
    tracking = consistency_cli.own_path(run, "label_tracking")
    if tracking.exists():
        routes = dirlab_runs.read_json(tracking)[f"0_{es}"]
        values |= {key: routes[key]["mean"] for key in ["forward", "reverse"]}
    return values


def collect(manifest: pl.Path) -> tuple[dict, list[str], int]:
    """Values by method label then subject, over the subjects every method has
    finished, those subjects and the number listed."""
    listed = read_subjects(manifest)
    values = {label: {} for label, *_ in design.METHODS}
    for subject in listed:
        for label, run, pairwise in design.METHODS:
            values[label][subject.name] = run_values(
                subject.run(run), subject.es, subject.frame_count, pairwise
            )
    names = [s.name for s in listed]
    subjects = [n for n in names if all(found[n] for found in values.values())]
    return values, subjects, len(names)


def case_table(found: dict, subjects: list[str]) -> np.ndarray:
    """Each group's Dice, the folded percentage and the training time (rows)
    for each subject (columns), NaN where a subject lacks a value."""
    keys = design.KEYS + ["folded", "seconds"]
    return np.array([[found[s].get(key, np.nan) for s in subjects] for key in keys])


def unregistered(found: dict, subjects: list[str]) -> np.ndarray:
    """Each group's mean Dice over subjects before registration."""
    return np.array(
        [
            np.mean([found[s]["unregistered"][key] for s in subjects])
            for key in design.KEYS
        ]
    )


def row(manifest: pl.Path) -> tuple:
    """The panel title, which notes any subject left out, methods (label,
    colour), their tables, the baselines differing from ftIDIR, the groups' tick
    labels and the Dice before registration."""
    values, subjects, total = collect(manifest)
    tables = {label: case_table(found, subjects) for label, found in values.items()}
    methods = [(label, design.COLORS[label]) for label in design.SHOWN]
    found = method_bars.marks(tables, design.FTIDIR, design.BASELINES)
    title = "Held-Out Dataset (CCTA)"
    if len(subjects) < total:
        title += f" (Draft: {len(subjects)} of {total} Subjects)"
    reference = unregistered(values[design.FTIDIR], subjects)
    return title, methods, tables, found, TICK_LABELS, reference
