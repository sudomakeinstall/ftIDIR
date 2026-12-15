"""Bar chart of one step of the greedy selection of
experiments/search/greedy.py (configs/dirlab_greedy.toml): each candidate added
to the features selected so far (the base at step 1), as its change in landmark
error from that selection (the mean of its three seeds) for the four landmark
sets of experiments/common/design.py, its training time relative to it and its
percentage of folded voxels (folding.json, from ftidir-consistency), sorted by
the selection criterion (the mean of the four changes), with the selection
itself and Temporal-IDIR below for comparison. The seed band is the
selection's. Lower is better throughout. Uses only the cases where every shown
run has finished, warning on partial results.

Usage: uv run python -m experiments.figures.greedy <dirlab_dir> <step> <out.pdf>
"""

# System
import pathlib as pl
import sys
import warnings

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.feature_bars as feature_bars

# Run directories (seeds 42, 43, 44) and candidates' prefix of the features
# selected before each step
SELECTED = {
    step: (
        design.seed_runs(design.SELECTED[: step - 1]),
        design.prefix(design.SELECTED[: step - 1]),
    )
    for step in range(1, len(design.SELECTED) + 2)
}


def steps() -> list[tuple[list[str], str]]:
    """Seed runs and candidates' prefix of the selection each step starts
    from, the base first."""
    return [SELECTED[k] for k in sorted(SELECTED)]


def selections(prefixes: list[str]) -> list[str | None]:
    """Feature selected at each step, from the next step's prefix; None for the
    last step."""
    return [
        after.removeprefix(f"{before}_")
        for before, after in zip(prefixes[:-1], prefixes[1:], strict=True)
    ] + [None]


def step_runs(dirlab_dir: pl.Path, step: int) -> list[tuple[str, str, str]]:
    """Run directory, label and group of each candidate of the step with a
    finished case."""
    seeds, prefix = SELECTED[step]
    found = []
    for name, (label, group) in design.CANDIDATES.items():
        method = f"{prefix}_{name}"
        if method != seeds[0] and any(dirlab_dir.glob(f"case*/{method}")):
            found.append((method, label, group))
    return found


def plot(dirlab_dir: pl.Path, step: int, out: pl.Path):
    seeds, prefix = SELECTED[step]
    candidates = step_runs(dirlab_dir, step)
    case_dirs = dirlab_runs.case_folders(dirlab_dir)
    shown = [(m, "pair_0_5") for m in seeds + [m for m, *_ in candidates]]
    shown += [(m, pair) for m, pair, _ in feature_bars.COMPARED]
    values = {
        (m, pair): {
            d.name: v
            for d in case_dirs
            if (v := dirlab_runs.run_values(d, m, pair)) is not None
        }
        for m, pair in shown
    }
    cases = [d.name for d in case_dirs if all(d.name in v for v in values.values())]
    if not cases:
        raise SystemExit(f"no case has every run of step {step} finished")
    if len(cases) < len(case_dirs):
        warnings.warn(
            f"partial result: {len(cases)} of {len(case_dirs)} cases",
            stacklevel=2,
        )
    runs = [(m, "pair_0_5") for m, *_ in candidates]
    runs += [(m, pair) for m, pair, _ in feature_bars.COMPARED]
    reference = [(m, "pair_0_5") for m in seeds]
    metrics = []
    by_key = {}
    for key, label in design.METRICS:
        used = [c for c in cases if all(key in values[r][c] for r in values)]
        if key in dirlab_runs.TRACKING:
            tracked = [r for r in values if r[1] == "pair_0_5"]
            used = [c for c in cases if all(key in values[r][c] for r in tracked)]
        if len(used) < len(cases):
            warnings.warn(
                f"partial result: {key} for {len(used)} of {len(cases)} cases",
                stacklevel=2,
            )
        if used:
            found, band = feature_bars.changes(values, runs, used, key, reference)
            metrics.append((label, used, found, band))
            by_key[key] = found
    if len(by_key) < len(design.METRICS):
        warnings.warn("partial result: ranked without every metric", stacklevel=2)
    order, eligible = feature_bars.selection_order(by_key, len(candidates))
    order = np.append(order, np.arange(len(candidates), len(runs)))
    metrics = [
        (label, used, [found[i] for i in order], band)
        for label, used, found, band in metrics
    ]
    seconds = np.mean(
        [feature_bars.case_values(values, r, cases, "seconds") for r in reference]
    )
    ratios = [
        feature_bars.case_values(values, runs[i], cases, "seconds").mean() / seconds
        for i in order
    ]
    folded = [
        feature_bars.case_values(values, runs[i], cases, "folded").mean() for i in order
    ]
    worst = [
        feature_bars.case_values(values, runs[i], cases, "folded").max() for i in order
    ]
    if any(np.isnan(folded)):
        warnings.warn("partial result: folding missing for some rows", stacklevel=2)
    reference_folded = np.mean(
        [feature_bars.case_values(values, r, cases, "folded") for r in reference], 0
    )
    row = len(candidates)
    metrics = [
        (label, used, found[:row] + [(0.0, 0.0)] + found[row:], band)
        for label, used, found, band in metrics
    ]
    ratios.insert(row, 1.0)
    folded.insert(row, reference_folded.mean())
    worst.insert(row, reference_folded.max())
    chosen = selections([prefix for _, prefix in steps()])[step - 1]
    labels = [
        f"\\textbf{{+ {label}}}" if method == f"{prefix}_{chosen}" else f"+ {label}"
        for method, label, _ in (candidates[i] for i in order[: len(candidates)])
    ]
    reference_label = "Base" if step == 1 else "Selection"
    labels += [reference_label] + [label for *_, label in feature_bars.COMPARED]
    fig = feature_bars.draw_panels(
        metrics,
        labels,
        ratios,
        folded,
        worst,
        len(candidates),
        reference_label,
        eligible,
    )
    if len(cases) < len(case_dirs):
        fig.suptitle(
            f"Draft: {len(cases)} of {len(case_dirs)} cases",
            color="#c0392b",
            fontsize=7,
            x=0.99,
            ha="right",
        )
    fig.savefig(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    plot(pl.Path(argv[0]).expanduser(), int(argv[1]), pl.Path(argv[2]))


if __name__ == "__main__":
    main()
