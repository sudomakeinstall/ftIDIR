"""Bar charts of the DIR-Lab tuning search's stages (cells and picks of
experiments/search/tuning_stages.py), as the greedy selection's figures
(experiments/figures/greedy.py): each setting's change in landmark error from
the greedy selection (the mean of its three seeds) for the four landmark sets
of experiments/common/design.py, its training time relative to the selection's
and its percentage of folded voxels, the mean over cases with the worst case.
Feasible settings come first by training time, above a dashed line; those
carried to the next stage are bold. Stage C keeps its seeds in order.

Usage: uv run python -m experiments.figures.tuning <dirlab_dir> <figures_dir>
"""

# System
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.feature_bars as feature_bars
import experiments.search.tuning_stages as tuning_stages

# Stage B1's cells shown; fewer steps are all infeasible
SHOWN = "_steps5k"


def selection_seeds(dirlab_dir: pl.Path) -> list[np.ndarray]:
    seeds = design.seed_runs(design.SELECTED)
    return [tuning_stages.run_table(dirlab_dir, run) for run in seeds]


def cell_values(dirlab_dir: pl.Path, suffix, seeds) -> np.ndarray:
    """A cell's run table, averaged over its runs; the selection's for None."""
    if suffix is None:
        return np.mean(seeds, 0)
    runs = [suffix] if isinstance(suffix, str) else suffix
    return np.mean(
        [
            tuning_stages.run_table(dirlab_dir, f"{design.SELECTION}_{run}")
            for run in runs
        ],
        0,
    )


def stage_order(
    found: list[dict], ordered: bool, count: int
) -> tuple[list[int], int | None]:
    """The first count rows with the feasible ones first, each group by
    training time, then the rest, and how many are feasible; the given order,
    and None, if ordered."""
    if ordered:
        return list(range(len(found))), None
    feasible = [tuning_stages.feasible(f) for f in found[:count]]
    order = sorted(range(count), key=lambda i: (not feasible[i], found[i]["time"]))
    return order + list(range(count, len(found))), sum(feasible)


def change_limit(metrics) -> float:
    """Half-width of the change axes: the largest interval's reach but for
    outliers beyond 0.5 mm, the seed bands and the margin."""
    reach = [
        abs(mean) + ci
        for *_, found, _ in metrics
        for mean, ci in found
        if abs(mean) < 0.5
    ]
    bands = [band for *_, band in metrics]
    return max(*reach, *bands, tuning_stages.NON_INFERIOR) * 1.1


def plot(dirlab_dir: pl.Path, stage: tuple, out: pl.Path):
    name, form, cells, carried = stage
    if name == "cycle":
        cells = cells + [("Selection", "", None)]
    if name == "steps":
        cells = [(first, "", run) for first, _, run in cells if run.endswith(SHOWN)]
    seeds = selection_seeds(dirlab_dir)
    selected = np.mean(seeds, 0)
    tables = [cell_values(dirlab_dir, suffix, seeds) for *_, suffix in cells]
    found = [tuning_stages.score(v, selected) for v in tables]
    ordered = name == "seeds"
    candidates = sum(suffix is not None for *_, suffix in cells)
    order, feasible = stage_order(found, ordered, candidates)
    metrics = []
    for k, (_, label) in enumerate(design.METRICS):
        changes = [
            (
                (tables[i][k] - selected[k]).mean(),
                feature_bars.interval(tables[i][k] - selected[k]),
            )
            for i in order
        ]
        band = 2 * np.std([seed[k].mean() for seed in seeds], ddof=1)
        metrics.append((label, None, changes, band))
    labels = []
    for i in order:
        first, second, suffix = cells[i]
        text = form.format(first, second) if second else first
        labels.append(f"\\textbf{{\\boldmath {text}}}" if suffix in carried else text)
    fig, axes = feature_bars.panels(len(metrics), len(labels))
    limit = change_limit(metrics)
    for ax, (label, _, changes, band) in zip(axes, metrics, strict=False):
        feature_bars.change_panel(ax, label, changes, band, limit)
    feature_bars.time_panel(
        axes[-2], [found[i]["time"] for i in order], (1,), "Selection"
    )
    feature_bars.fold_panel(
        axes[-1],
        [found[i]["folded"] for i in order],
        [found[i]["folded_case"] for i in order],
    )
    if name == "steps":
        axes[0].tick_params(axis="y", labelsize=6)
    separator = 4 if ordered else candidates
    feature_bars.finish(
        fig,
        axes,
        metrics,
        labels,
        separator,
        feasible,
        "Selection",
    )
    fig.savefig(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dirlab_dir = pl.Path(argv[0]).expanduser()
    figures_dir = pl.Path(argv[1])
    for stage in tuning_stages.stages(tuning_stages.read_decisions(dirlab_dir)):
        plot(dirlab_dir, stage, figures_dir / f"tuning-{stage[0]}.pdf")


if __name__ == "__main__":
    main()
