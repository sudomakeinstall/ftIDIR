"""Drift of points tracked through consecutive frames once around the cardiac
cycle on the held-out cardiac CTA subjects, starting at ED or ES, for the
methods of experiments/common/ccta_runs.py: after each registration the mean
distance between the tracked points and the direct registration from the
start frame (drift.json of ftidir-consistency), the median over subjects with
the interquartile range, on a log axis from the second step (the first is the
direct registration itself).

Usage: uv run python -m experiments.figures.cycle_drift <manifest> <out.pdf>
"""

# System
import pathlib as pl
import sys

# Third Party
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.paper_style as paper_style
from ftidir.cli import consistency as consistency_cli

STARTS = ["ED", "ES"]


def curves(drifts: list[tuple[dict, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Steps from the second on and each subject's mean drift (rows) at them,
    from (drift.json, start frame) per subject."""
    rows = [drift[start][1:] for drift, start in drifts]
    steps = np.array([entry["step"] for entry in rows[0]])
    return steps, np.array([[entry["mean_mm"] for entry in row] for row in rows])


def collect(manifest: pl.Path) -> dict:
    """(drift.json, start frame) per subject by method label then start, over
    the subjects every method has one for."""
    found = {}
    for subject in ccta_runs.read_subjects(manifest):
        paths = {
            label: consistency_cli.own_path(subject.run(run), "drift")
            for label, run, _ in design.METHODS
        }
        if not all(path.exists() for path in paths.values()):
            continue
        for label, path in paths.items():
            drift = dirlab_runs.read_json(path)
            for start, frame in zip(STARTS, [0, subject.es], strict=True):
                found.setdefault(label, {}).setdefault(start, []).append(
                    (drift, str(frame))
                )
    return found


def plot(manifest: pl.Path, out: pl.Path):
    paper_style.apply()
    found = collect(manifest)
    fig, axes = plt.subplots(
        1,
        len(STARTS),
        figsize=(paper_style.TEXT_WIDTH_IN, 2.3),
        sharey=True,
        layout="constrained",
    )
    for label in design.SHOWN:
        by_start, color = found[label], design.COLORS[label]
        for ax, start in zip(axes, STARTS, strict=True):
            steps, values = curves(by_start[start])
            low, middle, high = np.percentile(values, [25, 50, 75], axis=0)
            ax.fill_between(steps, low, high, color=color, alpha=0.2, lw=0)
            ax.plot(
                steps,
                middle,
                color=color,
                lw=1.1,
                ls="--" if label in design.HATCHED else "-",
                label=design.display(label),
            )
    for ax, start in zip(axes, STARTS, strict=True):
        ax.set_title(f"From {start}", loc="left", fontsize=8)
        ax.set_xlabel("Consecutive Registrations")
        ax.set_xlim(2, steps[-1])
        ax.set_xticks([2, 5, 10, 15, 20])
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.1, 0.3, 1, 3, 10]))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.grid(True, axis="y")
    axes[0].set_ylabel("Drift (mm)")
    count = len(next(iter(found.values()))["ED"])
    noun = "Subject" if count == 1 else "Subjects"
    fig.suptitle(f"Drift Around the Cycle ({count} {noun})", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=len(labels),
        fontsize=6,
        frameon=False,
    )
    fig.savefig(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    plot(pl.Path(argv[0]), pl.Path(argv[1]))


if __name__ == "__main__":
    main()
