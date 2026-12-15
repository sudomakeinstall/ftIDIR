"""Numbers quoted in the text of the paper, written as LaTeX definitions that
paper/main.tex reads with \\val{<key>}, so the text follows the results instead
of copies of them: on POPI (experiments/common/popi_runs.py) and cardiac CTA
(experiments/common/ccta_runs.py and experiments/tables/ccta_structures.py),
each method's mean error or Dice per group, the percentage of folded voxels
(mean and worst subject), mean training time, the subjects counted and the
speedup of ftIDIR over Temporal-IDIR, and on cardiac CTA the median drift once
around the cycle (experiments/figures/cycle_drift.py) and the range of its
images' pixel size, slice spacing, slice count and extent along z (from their
headers), and the stability of their labels: the coefficient of variation over
the phases of the trabecular and myocardial volumes, and the change of
myocardial volume between ED and ES. Aggregates only. Whether each baseline
differs from ftIDIR is listed as comments, for checking the words of the text
by hand. On DIR-Lab, the same per method as on POPI, and on both, also each
group's landmark error before registration, the mean over cases.

Usage: uv run python -m experiments.numbers.paper <dirlab_dir> <popi_dir> \
           <out_dir> [<ccta_manifest>]
       (writes <out_dir>/dirlab.tex, <out_dir>/popi.tex and, given the
       manifest, <out_dir>/ccta.tex)
"""

# System
import pathlib as pl
import sys

# Third Party
import itk
import numpy as np

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.method_bars as method_bars
import experiments.common.popi_runs as popi_runs
import experiments.figures.cycle_drift as cycle_drift
import experiments.figures.results as results_figure
import experiments.tables.ccta_structures as ccta_structures_table
from ftidir import config, labels

SLUGS = {
    "ftIDIR": "ftidir",
    design.BEFORE_TUNING: "before",
    "IDIR": "idir",
    design.IDIR_JACOBIAN: "idir-jacobian",
    design.TEMPORAL_NO_CHAIN: "temporal-no-chain",
    "ccIDIR": "ccidir",
    "Temporal-IDIR": "temporal",
}
KEYS = design.KEYS
FOLDED, SECONDS = -2, -1


def fixed(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def significant(value: float, figures: int = 2) -> str:
    """value to figures significant figures, keeping trailing zeros, also
    where rounding reaches the next power of ten (0.0997 -> 0.10)."""
    rounded = float(f"{value:.{figures}g}")
    if rounded == 0:
        return "0"
    decimals = figures - 1 - int(np.floor(np.log10(abs(rounded))))
    return f"{rounded:.{max(decimals, 0)}f}"


def percent(value: float, figures: int = 2) -> str:
    """value, already in percent, to figures significant figures, with \\%."""
    if value == 0:
        return "0\\%"
    return f"{significant(value, figures)}\\%"


def duration(seconds: float) -> str:
    """Seconds below 90 s, else minutes below 90 min, else hours."""
    if seconds < 90:
        return f"{seconds:.0f}\\,s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f}\\,min"
    return f"{seconds / 3600:.1f}\\,h"


def method_values(
    prefix: str, tables: dict, digits: int, names: list[str] = KEYS
) -> dict[str, str]:
    """Each method's mean per group (names), folded voxels and mean time."""
    values = {}
    for label, table in tables.items():
        key = f"{prefix}/{SLUGS[label]}"
        for row, name in enumerate(names):
            if not np.all(np.isnan(table[row])):
                values[f"{key}/{name}"] = fixed(np.nanmean(table[row]), digits)
        values[f"{key}/folded-mean"] = percent(np.mean(table[FOLDED]))
        values[f"{key}/folded-worst"] = percent(np.max(table[FOLDED]))
        values[f"{key}/time"] = duration(np.mean(table[SECONDS]))
    temporal, no_chain, ftidir = (
        np.mean(tables[m][SECONDS])
        for m in ["Temporal-IDIR", design.TEMPORAL_NO_CHAIN, "ftIDIR"]
    )
    values[f"{prefix}/speedup"] = f"{temporal / ftidir:.0f}"
    values[f"{prefix}/speedup-no-chain"] = f"{no_chain / ftidir:.1f}"
    values[f"{prefix}/chain-cost"] = f"{temporal / no_chain:.1f}"
    return values


def verdicts(found: dict, names: list[str] = KEYS) -> list[str]:
    """Comment lines on whether each baseline differs from ftIDIR per group."""
    return [
        f"% {label} vs ftIDIR, {name}: {'differs' if mark else 'does not differ'}"
        for label, marks in found.items()
        for name, mark in zip(names, marks, strict=True)
    ]


def hd95_marks(found: dict, baselines: list[str], metric: str = "hd95") -> dict:
    """Whether each baseline's HD95 of metric (mean over structures) differs
    from ftIDIR, by the paired t-tests of method_bars.significant over
    subjects, Holm-adjusted over the baselines."""
    tables = {
        label: np.array([[s[metric][-1] for s in found[label].values()]])
        for label in [*baselines, "ftIDIR"]
    }
    marks = method_bars.significant(tables)
    return {label: marks[i] for i, label in enumerate(baselines)}


def span_of(values: list[float], form) -> str:
    """Range of values as a--b, each written with form, or one value if both
    ends are written alike."""
    low, high = form(min(values)), form(max(values))
    return low if low == high else f"{low}--{high}"


def span(values: list[float], digits: int) -> str:
    """span_of values to digits decimals."""
    return span_of(values, lambda value: fixed(value, digits))


def header(path: pl.Path) -> tuple[np.ndarray, np.ndarray]:
    """Size and spacing (xyzt) of a 4D image, from its header."""
    reader = itk.ImageFileReader[itk.Image[itk.F, 4]].New(
        FileName=str(pl.Path(path).expanduser())
    )
    reader.UpdateOutputInformation()
    image = reader.GetOutput()
    size = np.array(image.GetLargestPossibleRegion().GetSize(), dtype=float)
    return size, np.array(image.GetSpacing())


def geometry_values(dataset: str, paths: list[pl.Path]) -> dict:
    """Range over images of in-plane pixel size and slice spacing (mm), slice
    count and extent along z (mm)."""
    sizes, spacings = zip(*(header(path) for path in paths), strict=True)
    return {
        f"{dataset}/pixel-mm": span([s[i] for s in spacings for i in (0, 1)], 2),
        f"{dataset}/slice-mm": span([s[2] for s in spacings], 1).removesuffix(".0"),
        f"{dataset}/slices": span([n[2] for n in sizes], 0),
        f"{dataset}/extent-mm": span(
            [n[2] * s[2] for n, s in zip(sizes, spacings, strict=True)], 0
        ),
    }


def variation(volumes: np.ndarray) -> float:
    """Coefficient of variation in percent."""
    return float(100 * np.std(volumes) / np.mean(volumes))


def label_stability(tb: list[np.ndarray], myo: list[np.ndarray], ed_es) -> dict:
    """From the trabecular and myocardial volume of each phase per subject and
    each subject's (ED, ES): the range of the trabecular coefficient of
    variation, the largest myocardial one, and the range and median of the
    change of myocardial volume from ED to ES, all in percent."""
    changes = [
        100 * abs(m[es] - m[ed]) / m[ed] for m, (ed, es) in zip(myo, ed_es, strict=True)
    ]
    return {
        "ccta/tb-cv": span([variation(v) for v in tb], 0),
        "ccta/myo-cv": fixed(max(variation(v) for v in myo), 1),
        "ccta/myo-edes": span(changes, 1),
        "ccta/myo-edes-median": fixed(float(np.median(changes)), 1),
    }


def ccta_label_stability(manifest: pl.Path, subjects: list[str]) -> dict:
    """label_stability of the subjects' labels, by voxel count."""
    study = config.load_study(manifest)
    tb, myo, ed_es = [], [], []
    for subject, found in zip(
        study.subjects, ccta_runs.read_subjects(manifest), strict=True
    ):
        if subject.name not in subjects:
            continue
        seq_io = found.seq_io
        ids = {
            name: i for i, name in labels.read_label_names(seq_io.label_names).items()
        }
        maps = [
            labels.read_labels(config.frame_path(seq_io.labels, frame)).array
            for frame in range(found.frame_count)
        ]
        tb.append(np.array([(m == ids["TB"]).sum() for m in maps], float))
        myo.append(np.array([(m == ids["Myo"]).sum() for m in maps], float))
        ed_es.append(tuple(subject.reference_frames[:2]))
    return label_stability(tb, myo, ed_es)


def ccta_images(manifest: pl.Path, subjects: list[str]) -> list[pl.Path]:
    return [
        subject.seq_io.img
        for subject in ccta_runs.read_subjects(manifest)
        if subject.name in subjects
    ]


def definitions(
    values: dict[str, str], comments: list[str], source: str = "numbers/paper.py"
) -> str:
    lines = [f"% Generated by experiments/{source}; do not edit by hand."]
    lines += comments
    lines += [f"\\defvalue{{{key}}}{{{value}}}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def initial_error(run: pl.Path, key: str, frames) -> float | None:
    """A case's mean landmark error before registration from frame 0 to each
    of frames, in key's landmark set; None unless every pair has it."""
    paths = [run / f"pair_0_{frame}" / "metrics.json" for frame in frames]
    if not paths or not all(path.exists() for path in paths):
        return None
    errors = [
        dirlab_runs.read_json(path).get(f"landmarks_{key}_initial_mm") for path in paths
    ]
    return None if None in errors else float(np.mean(errors))


def unregistered_values(prefix: str, runs: list[tuple[pl.Path, int]]) -> dict:
    """The mean over cases of the landmark error before registration from
    EI to EE and of the sampled landmarks over exhalation and inhalation,
    from each case's run and expiration phase; a group only if some case
    has it."""
    groups = {"extreme": [], "sampled": [], "inhalation": []}
    for run, expiration in runs:
        groups["extreme"].append(initial_error(run, "extreme", [expiration]))
        groups["sampled"].append(initial_error(run, "sampled", range(1, expiration)))
        groups["inhalation"].append(
            initial_error(run, "sampled", range(expiration + 1, design.PHASES))
        )
    return {
        f"{prefix}/unregistered/{name}": fixed(np.mean(found), 2)
        for name, errors in groups.items()
        if (found := [e for e in errors if e is not None])
    }


def dirlab(dirlab_dir: pl.Path) -> str:
    case_dirs = dirlab_runs.case_folders(dirlab_dir)
    _, _, tables, found, _ = results_figure.dirlab_row(dirlab_dir)
    numbers = method_values("dirlab", tables, 2)
    runs = [(d / "pairwise_cc", 5) for d in case_dirs]
    numbers |= unregistered_values("dirlab", runs)
    comments = [f"% Holm-adjusted paired t-tests, alpha {method_bars.ALPHA}"]
    return definitions(numbers, comments + verdicts(found))


def popi(popi_dir: pl.Path) -> str:
    values, cases = popi_runs.collect(popi_dir)
    _, _, tables, found, _ = popi_runs.row(popi_dir)
    numbers = {"popi/subjects": str(len(cases))}
    numbers |= method_values("popi", tables, 2, design.LUNG_KEYS)
    runs = [
        (
            popi_dir / case / "pairwise_cc",
            popi_runs.EXPIRATION.get(case, popi_runs.DEFAULT_EXPIRATION),
        )
        for case in cases
    ]
    numbers |= unregistered_values("popi", runs)
    comments = [f"% Holm-adjusted paired t-tests, alpha {method_bars.ALPHA}"]
    return definitions(numbers, comments + verdicts(found, design.LUNG_KEYS))


def drift_values(found: dict) -> dict:
    """Each method's median drift over subjects after the last consecutive
    registration around the cycle, from each start, from cycle_drift.collect."""
    return {
        f"ccta/{SLUGS[label]}/drift-{start.lower()}": fixed(
            float(np.median(cycle_drift.curves(drifts)[1][:, -1])), 1
        )
        for label, starts in found.items()
        for start, drifts in starts.items()
    }


def ccta(manifest: pl.Path) -> str:
    _, subjects, _ = ccta_runs.collect(manifest)
    _, _, tables, found, _, _ = ccta_runs.row(manifest)
    numbers = {"ccta/subjects": str(len(subjects))}
    numbers |= geometry_values("ccta", ccta_images(manifest, subjects))
    numbers |= ccta_label_stability(manifest, subjects)
    numbers |= method_values("ccta", tables, 2)
    pairs = design.pairs_charged(ccta_runs.FRAMES)
    numbers["ccta/pairs"] = str(pairs)
    for label, slug in [("IDIR", "idir"), ("ccIDIR", "ccidir")]:
        seconds = np.mean(tables[label][SECONDS]) / pairs
        numbers[f"ccta/{slug}/time-network"] = duration(seconds)
    found_structures, _, _ = ccta_structures_table.collect(manifest)
    metrics = ["hd95"] + [f"hd95-{r}" for r in ccta_structures_table.TRACKED]
    for label, row in ccta_structures_table.means(found_structures).items():
        slug = SLUGS.get(label, "unregistered")
        for metric in metrics:
            numbers[f"ccta/{slug}/{metric}"] = fixed(row[metric][-1], 1)
    numbers |= drift_values(cycle_drift.collect(manifest))
    baselines = design.BASELINES
    comments = [f"% Holm-adjusted paired t-tests, alpha {method_bars.ALPHA}"]
    comments += verdicts(found)
    for metric in metrics:
        comments += verdicts(hd95_marks(found_structures, baselines, metric), [metric])
    return definitions(numbers, comments)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dirlab_dir, popi_dir, out_dir, *manifest = (pl.Path(a).expanduser() for a in argv)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dirlab.tex").write_text(dirlab(dirlab_dir))
    (out_dir / "popi.tex").write_text(popi(popi_dir))
    if manifest:
        (out_dir / "ccta.tex").write_text(ccta(manifest[0]))


if __name__ == "__main__":
    main()
