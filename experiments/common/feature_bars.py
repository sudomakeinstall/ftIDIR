"""Bar panels of the greedy selection's figures
(experiments/figures/greedy.py): for each candidate, its change in landmark
error from a reference (the mean of the reference's seed runs) and its 95%
interval over cases, one panel per landmark set (the 300 landmarks of T00 ->
T50, the same landmarks tracked frame by frame to T50 forward and in reverse,
and the 75 landmarks of T00 -> T10..T40), green where it improves and red where
it worsens, over the reference's seed band, its training time relative to the
reference and its percentage of folded voxels, both on log axes. Rows follow
the selection's order.
"""

# Third Party
import matplotlib.colors
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np

# Internal
import experiments.common.paper_style as paper_style

# Two-sided 95% quantiles of Student's t by degrees of freedom
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
T_95_LARGE = 2.262
# Lower and higher landmark error: a teal and a coral red, apart in hue
# under red-green colour blindness; the rest neutral
BETTER_COLOR = "#2a9d8f"
WORSE_COLOR = "#e15759"
BAND_COLOR = "#a3a29c"
TIME_COLOR = "#a3a29c"
FOLD_COLOR = "#a3a29c"
# Folded percentage below which bars start
FOLD_FLOOR = 1e-6
WORST_CASE = matplotlib.lines.Line2D(
    [],
    [],
    color=paper_style.INK,
    marker="|",
    ms=5,
    mew=0.8,
    ls="",
    label="Worst Case (Folding)",
)
# Run directory, pair directory and label of the full methods shown below the
# features for comparison: Temporal-IDIR in its published settings
COMPARED = [("temporal_idir_weighted_taylor", "pair_0_5", "Temporal-IDIR")]


def interval(differences: np.ndarray) -> float:
    """Half-width of the 95% t interval of the mean."""
    n = len(differences)
    if n < 2:
        return 0.0
    return T_95.get(n - 1, T_95_LARGE) * differences.std(ddof=1) / np.sqrt(n)


def case_values(values, run, cases, key) -> np.ndarray:
    return np.array([values[run][case].get(key, np.nan) for case in cases])


def changes(
    values, runs, cases, key, reference
) -> tuple[list[tuple[float, float]], float]:
    """Mean change from the reference, the mean of the seed runs of reference,
    and its 95% interval for each run (NaN where a case lacks the metric), and
    the reference's seed band (twice the standard deviation of the seed
    means)."""
    seeds = [case_values(values, run, cases, key) for run in reference]
    band = 2 * np.std([seed.mean() for seed in seeds], ddof=1)
    reference = np.mean(seeds, 0)
    found = []
    for run in runs:
        differences = case_values(values, run, cases, key) - reference
        found.append((differences.mean(), interval(differences)))
    return found, band


def criterion(by_key: dict, count: int) -> list[float]:
    """The greedy selection's criterion of each of the first count rows: the
    mean of its changes over the metrics."""
    return [np.mean([by_key[key][row][0] for key in by_key]) for row in range(count)]


def selection_order(by_key: dict, count: int) -> tuple[list[int], int]:
    """The first count rows in the selection's order, the eligible ones (not
    worsening T00 -> T50) first, each group by criterion, and how many are
    eligible."""
    scores = criterion(by_key, count)
    eligible = [by_key["extreme"][row][0] <= 0 for row in range(count)]
    order = sorted(range(count), key=lambda row: (not eligible[row], scores[row]))
    return order, sum(eligible)


def bar_label(ax, text, xy):
    ax.annotate(
        text,
        xy,
        xytext=(2, 0),
        textcoords="offset points",
        va="center",
        fontsize=5,
        color=paper_style.MUTED,
    )


def clipped_label(ax, text, row, edge, fill):
    """The value of a bar clipped at edge, inside the bar's end."""
    ax.annotate(
        text,
        (edge, row),
        xytext=(-2 if edge > 0 else 2, 0),
        textcoords="offset points",
        ha="right" if edge > 0 else "left",
        va="center",
        fontsize=5,
        color=text_color(fill),
    )


def folded_label(percent: float) -> str:
    if np.isnan(percent):
        return "n/a"
    if percent == 0:
        return "0"
    if percent >= 1e-3:
        return f"{percent:.2g}"
    mantissa, exponent = f"{percent:.0e}".split("e")
    return f"${mantissa}{{\\cdot}}10^{{{int(exponent)}}}$"


def ratio_label(ratio: float) -> str:
    """The ratio to two significant figures."""
    return f"$\\times${ratio:#.2g}".rstrip(".")


def text_color(fill: str) -> str:
    """Ink or white, whichever reads on the fill."""
    luminance = np.dot(matplotlib.colors.to_rgb(fill), [0.299, 0.587, 0.114])
    return paper_style.INK if luminance > 0.5 else "white"


def change_panel(ax, label, found, band, limit):
    """Changes in landmark error (mean and 95% interval per row), green if lower and
    red if higher, over a tint of the seed band, clipped at limit with their
    value."""
    ax.axvspan(-band, band, color=BAND_COLOR, alpha=0.25, lw=0)
    for row, (mean, ci) in enumerate(found):
        if np.isnan(mean):
            continue
        color = BETTER_COLOR if mean < 0 else WORSE_COLOR
        shown = float(np.clip(mean, -limit, limit))
        ax.barh(row, shown, height=0.7, color=color, lw=0)
        if mean > limit:
            clipped_label(ax, f"{mean:+.1f}$\\rightarrow$", row, limit, color)
        elif mean < -limit:
            clipped_label(ax, f"$\\leftarrow${mean:+.1f}", row, -limit, color)
        else:
            ax.errorbar(mean, row, xerr=ci, color=paper_style.INK, lw=0.5)
    ax.axvline(0, color=paper_style.MUTED, lw=0.6)
    ax.set_xlim(-limit, limit)
    ax.set_xlabel(label, fontsize=5.5)
    ax.tick_params(axis="x", labelsize=5.5)


def time_panel(ax, ratios, ticks=(1, 8, 64), reference="Start"):
    """Training times relative to reference on a log axis."""
    for row, ratio in enumerate(ratios):
        ax.barh(row, ratio - 1, left=1, height=0.7, color=TIME_COLOR, lw=0)
        bar_label(ax, ratio_label(ratio), (max(ratio, 1), row))
    ax.set_xscale("log")
    ax.set_xlim(min(0.8, min(ratios) * 0.8), max(ratios) * 3)
    ax.set_xticks(ticks, [f"$\\times${tick:g}" for tick in ticks], fontsize=6)
    ax.minorticks_off()
    ax.axvline(1, color=paper_style.MUTED, lw=0.6)
    ax.set_xlabel(f"Training\nTime\n($\\times$ {reference})")


def fold_panel(ax, folded, worst):
    """Mean percentages of folded voxels as bars from FOLD_FLOOR and worst
    cases as ticks on a log axis."""
    for row, (percent, case) in enumerate(zip(folded, worst, strict=True)):
        if not np.isnan(percent) and percent > FOLD_FLOOR:
            ax.barh(
                row,
                percent - FOLD_FLOOR,
                left=FOLD_FLOOR,
                height=0.7,
                color=FOLD_COLOR,
                lw=0,
            )
        if not np.isnan(case) and case > FOLD_FLOOR:
            ax.plot(case, row, marker="|", ms=5, color=paper_style.INK, mew=0.8)
        shown = np.nanmax([percent, case, FOLD_FLOOR])
        bar_label(ax, folded_label(percent), (shown, row))
    ax.set_xscale("log")
    ax.set_xlim(FOLD_FLOOR, max(np.nanmax(worst), 0.1) * 30)
    ax.set_xticks([1e-4, 1e-2, 1], ["$10^{-4}$", "", "1"])
    ax.tick_params(axis="x", labelsize=6)
    ax.minorticks_off()
    ax.set_xlabel("Folded\nVoxels\n(\\%)")


def panels(count: int, rows: int):
    """A figure of count change panels and two narrower ones, rows tall."""
    paper_style.apply()
    return plt.subplots(
        1,
        count + 2,
        figsize=(paper_style.TEXT_WIDTH_IN, 0.14 * rows + 1.1),
        sharey=True,
        width_ratios=[1] * count + [0.55, 0.55],
        layout="constrained",
    )


def finish(fig, axes, metrics, labels, separator, eligible, reference):
    """Row labels and lines, the shared change label and the legend."""
    for ax in axes:
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        if separator < len(labels):
            ax.axhline(separator - 0.5, color=paper_style.MUTED, lw=0.8)
        if eligible is not None and eligible < separator:
            ax.axhline(eligible - 0.5, color=paper_style.MUTED, lw=0.5, ls="--")
    axes[0].set_yticks(np.arange(len(labels)), labels)
    supxlabel = fig.supxlabel(
        f"Change in Landmark Error from {reference} (mm)", fontsize=8
    )
    band = plt.Rectangle(
        (0, 0),
        1,
        1,
        facecolor=BAND_COLOR,
        alpha=0.25,
        lw=0,
        label="Seed Band (2 s.d.)",
    )
    legend = fig.legend(
        handles=[band, WORST_CASE],
        loc="outside lower center",
        ncol=2,
        fontsize=6,
        frameon=False,
    )
    fig.canvas.draw()
    left = axes[0].get_position().x0
    right = axes[len(metrics) - 1].get_position().x1
    top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
    # Above the legend, which the layout also puts at the bottom, with the
    # layout frozen so that saving keeps both where they are
    supxlabel.set_position(((left + right) / 2, top))
    supxlabel.set_verticalalignment("bottom")
    legend.set_bbox_to_anchor(((left + right) / 2, 0), fig.transFigure)
    fig.set_layout_engine("none")


def draw_panels(
    metrics,
    labels,
    ratios,
    folded,
    worst,
    separator,
    reference,
    eligible=None,
):
    """The rows' changes in landmark error from the reference, one panel per metric of
    metrics (label, cases, changes in row order, seed band) on a shared
    symmetric axis as wide as the largest improvement's interval, larger
    changes clipped with their value, their training times relative to it and
    their percentages of folded voxels, mean and worst case, with a line above
    row separator and a thin dashed one below the first eligible rows."""
    best = [ci - mean for *_, found, _ in metrics for mean, ci in found if mean < 0]
    limit = max(max(best, default=0.5), *[band for *_, band in metrics]) * 1.1
    fig, axes = panels(len(metrics), len(labels))
    for ax, (label, _, found, band) in zip(axes, metrics, strict=False):
        change_panel(ax, label, found, band, limit)
    time_panel(axes[-2], ratios)
    fold_panel(axes[-1], folded, worst)
    finish(fig, axes, metrics, labels, separator, eligible, reference)
    return fig
