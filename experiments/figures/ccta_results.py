"""Dice, HD95, training times and folded voxels on the held-out cardiac CTA
subjects in one row, as bars of experiments/common/method_bars.py: Dice read by
experiments/common/ccta_runs.py and HD95 by experiments/common/ccta_hd95.py,
each grouped as the landmark sets are, with its value before registration
dashed.

Usage: uv run python -m experiments.figures.ccta_results <manifest> <out.pdf>
"""

# System
import pathlib as pl
import sys

# Third Party
import matplotlib.pyplot as plt
import numpy as np

# Internal
import experiments.common.ccta_hd95 as ccta_hd95
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.method_bars as method_bars
import experiments.common.paper_style as paper_style

CAP = 16.0


def figure(row, hd95_tables, hd95_reference, pairs):
    paper_style.apply()
    title, methods, tables, found, labels, reference = row
    slots = len(methods)
    hd95_found = method_bars.marks(hd95_tables, design.FTIDIR, design.BASELINES)
    fig = plt.figure(figsize=(paper_style.TEXT_WIDTH_IN, 2.6), layout="constrained")
    side = 0.16 * slots
    dice, hd95, times, folds = fig.subplots(1, 4, width_ratios=[3.6, 3.6, side, side])
    method_bars.draw_errors(dice, methods, tables, found, 1.0, slots, "Dice", reference)
    method_bars.draw_errors(
        hd95,
        methods,
        hd95_tables,
        hd95_found,
        CAP,
        slots,
        "HD95 (mm)",
        hd95_reference,
    )
    for ax in [dice, hd95]:
        ax.set_xticks(np.arange(len(labels)), labels, fontsize=5)
    top = max(float(np.mean(tables[m][-1])) for m, _ in methods)
    method_bars.draw_times(times, methods, tables, slots, pairs, top)
    worst = max(float(np.nanmax(tables[m][-2])) for m, _ in methods)
    method_bars.draw_folding(folds, methods, tables, slots, max(worst, 0.1) * 30)
    fig.suptitle(title, fontsize=7.5)
    fig.legend(
        handles=[method_bars.handle(label, color) for label, color in methods]
        + [method_bars.UNREGISTERED, method_bars.WORST_CASE],
        ncol=slots + 2,
        **method_bars.LEGEND,
    )
    method_bars.narrow_outlined(fig)
    return fig


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    manifest = pl.Path(argv[0])
    hd95_tables, hd95_reference, *_ = ccta_hd95.collect(manifest)
    pairs = design.pairs_charged(ccta_runs.FRAMES)
    fig = figure(ccta_runs.row(manifest), hd95_tables, hd95_reference, pairs)
    fig.savefig(argv[1])


if __name__ == "__main__":
    main()
