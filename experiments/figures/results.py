"""Landmark errors, training times and folded voxels as bars of
experiments/common/method_bars.py, read by experiments/common/dirlab_runs.py
and experiments/common/popi_runs.py: on DIR-Lab and on POPI, the methods of
experiments/common/design.py shown in the main text, seed 42 each; and for the
supplement, on DIR-Lab, the base network and the selection after each greedy
step (experiments/figures/greedy.py), as the mean of their three seeds per
case, as the selection decided, and ftIDIR, the final pick of
experiments/search/tuning.py (seed 42).

Usage: uv run python -m experiments.figures.results <projects_dir> <dirlab.pdf> \
         <popi.pdf> <dirlab-stages.pdf>
"""

# System
import json
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.method_bars as method_bars
import experiments.common.popi_runs as popi_runs
import experiments.figures.greedy as greedy_figure
import experiments.search.heldout_pick as heldout_pick

# Light to dark along the selection, ending at ftIDIR's colour
PROGRESSION_COLORS = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6"]
# ftIDIR as the last step of the selection
FINAL = "+ Tuning: ftIDIR (Ours)"
# POPI has no base or selection bars, whose spread sets DIR-Lab's 3 mm
POPI_CAP = 2.0


def progression(dirlab_dir: pl.Path) -> list[tuple[str, list[str], str]]:
    """Label, runs and colour of the base and of the selection after each
    greedy step (seeds 42-44), and of ftIDIR (seed 42)."""
    greedy, tuning = (
        json.loads((dirlab_dir / name).read_text())
        for name in ["greedy.json", "tuning.json"]
    )
    selected = [d["selected"] for d in greedy if d["selected"]]
    labels = ["Base"] + [f"+ {design.CANDIDATES[s][0]}" for s in selected]
    runs = [seeds for seeds, _ in greedy_figure.steps()]
    found = list(zip(labels, runs, PROGRESSION_COLORS, strict=True))
    final = heldout_pick.final_run(greedy, tuning)
    return found + [(FINAL, [final], design.COLORS[design.FTIDIR])]


def dirlab_runs_of(dirlab_dir: pl.Path) -> list[tuple[str, str, bool]]:
    """The methods of experiments/common/design.py with their DIR-Lab runs, whose
    selection before tuning and ftIDIR are those of the greedy selection and
    the tuning."""
    greedy, tuning = (
        json.loads((dirlab_dir / name).read_text())
        for name in ["greedy.json", "tuning.json"]
    )
    selected = [d["selected"] for d in greedy if d["selected"]]
    runs = {
        design.BEFORE_TUNING: design.prefix(selected),
        design.FTIDIR: heldout_pick.final_run(greedy, tuning),
    }
    return [
        (label, runs.get(label, run), pairwise)
        for label, run, pairwise in design.METHODS
    ]


def dirlab_row(dirlab_dir: pl.Path) -> tuple:
    """The panel title, methods (label, colour), their tables, the baselines
    differing from ftIDIR and the landmark sets' tick labels on DIR-Lab, which
    has no inhalation landmarks."""
    tables = {
        label: dirlab_runs.case_table(dirlab_dir, run, pairwise)
        for label, run, pairwise in dirlab_runs_of(dirlab_dir)
    }
    methods = [(label, design.COLORS[label]) for label in design.SHOWN]
    found = method_bars.marks(tables, design.FTIDIR, design.BASELINES)
    labels = method_bars.tick_labels()
    return "Development Dataset (DIR-Lab)", methods, tables, found, labels


def stages_row(dirlab_dir: pl.Path) -> tuple:
    """dirlab_row for the base, the selection after each greedy step and
    ftIDIR, without significance marks."""
    methods, tables = [], {}
    for label, runs, color in progression(dirlab_dir):
        methods.append((label, color))
        seeds = [dirlab_runs.case_table(dirlab_dir, run, False) for run in runs]
        tables[label] = np.mean(seeds, axis=0)
    labels = method_bars.tick_labels()
    return "Development Dataset (DIR-Lab)", methods, tables, {}, labels


def plot(projects_dir: pl.Path, dirlab_out: pl.Path, popi_out: pl.Path, stages_out):
    pairs = design.pairs_charged(design.PHASES)
    for row, out, cap in [
        (dirlab_row(projects_dir / "dirlab"), dirlab_out, 3.0),
        (popi_runs.row(projects_dir / "popi"), popi_out, POPI_CAP),
    ]:
        method_bars.figure([row], row[1], pairs, cap=cap).savefig(out)
    stages = stages_row(projects_dir / "dirlab")
    method_bars.figure([stages], stages[1], pairs).savefig(stages_out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    plot(*(pl.Path(a).expanduser() for a in argv))


if __name__ == "__main__":
    main()
