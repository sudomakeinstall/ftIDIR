"""Bars of methods' landmark errors (or Dice, or HD95) grouped by landmark set,
one row per dataset, with the method labels and colours shared by every
figure and table of the paper: each method's
mean over cases with one standard deviation, an asterisk over each baseline
that differs from ftIDIR (paired t-tests over cases, Holm-adjusted within each
landmark set), and in panels of their own each method's mean training time
per case and its percentage of folded voxels, the mean over cases with the
worst case.
"""

# Third Party
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

# Internal
import experiments.common.design as design
import experiments.common.feature_bars as feature_bars
import experiments.common.paper_style as paper_style

ALPHA = 0.05
WORST_CASE = matplotlib.lines.Line2D(
    [],
    [],
    color=paper_style.INK,
    marker="_",
    ms=6,
    mew=0.8,
    ls="",
    label="Worst Case (Folding)",
)
HATCH = "//////"
# Every bar's outline (pt), which narrow_outlined takes back off its width
OUTLINE = 0.8
OUTLINED = "outlined"
UNREGISTERED_STYLE = {"color": paper_style.MUTED, "lw": 0.8, "ls": "--"}
UNREGISTERED = matplotlib.lines.Line2D(
    [], [], label="Unregistered", **UNREGISTERED_STYLE
)
GROUP = 0.86
# Keywords of the figure legends, beneath the panels
LEGEND = {
    "loc": "outside lower center",
    "fontsize": 6,
    "frameon": False,
    "handletextpad": 0.3,
    "columnspacing": 1.0,
    "handlelength": 1.5,
}
# Training times are drawn from 10 s on a log axis, with room for their
# labels
TIME_FLOOR = 10
TIME_HEADROOM = 40


def bar_style(label: str, color: str) -> dict:
    """Bar keywords of a method, outlined in its colour so that a variant's
    outline, which closes its white hatching, widens no bar more than
    another."""
    style = {"facecolor": color, "edgecolor": color, "lw": OUTLINE, "gid": OUTLINED}
    if label in design.HATCHED:
        return style | {"hatchcolor": "white", "hatch": HATCH}
    return style


def narrow_outlined(fig):
    """Narrow each outlined bar of fig by its outline about its centre, so
    that it appears as wide as drawn, once fig's layout is final."""
    fig.draw_without_rendering()
    for ax in fig.axes:
        origin, unit = ax.transData.transform([(0, 1), (1, 1)])
        outline = OUTLINE * fig.dpi / 72 / (unit[0] - origin[0])
        for bar in ax.patches:
            if bar.get_gid() == OUTLINED:
                bar.set_x(bar.get_x() + outline / 2)
                bar.set_width(bar.get_width() - outline)


def handle(label: str, color: str) -> plt.Rectangle:
    """Legend entry of a method."""
    return plt.Rectangle(
        (0, 0), 1, 1, label=design.display(label), **bar_style(label, color)
    )


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values, in the input's shape."""
    flat = p_values.ravel()
    order = np.argsort(flat)
    scaled = (len(flat) - np.arange(len(flat))) * flat[order]
    adjusted = np.empty_like(flat)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1)
    return adjusted.reshape(p_values.shape)


def significant(tables: dict[str, np.ndarray]) -> np.ndarray:
    """Whether the last method differs from each other method (rows) in each
    column, by paired t-tests over the cases having the column's value,
    Holm-adjusted within each column."""
    *baselines, ftidir = tables
    p_values = np.array(
        [
            scipy.stats.ttest_rel(
                tables[ftidir], tables[b], axis=1, nan_policy="omit"
            ).pvalue
            for b in baselines
        ]
    )
    return np.stack([holm(column) for column in p_values.T], 1) < ALPHA


def marks(tables: dict[str, np.ndarray], ftidir: str, baselines: list[str]) -> dict:
    """Whether each baseline differs from ftIDIR on each landmark set."""
    found = significant({label: tables[label][:-2] for label in [*baselines, ftidir]})
    return dict(zip(baselines, found, strict=True))


def draw_errors(ax, methods, tables, found, cap, slots, ylabel, reference=None):
    """Each method's mean value and standard deviation over cases in each
    landmark set (the rows of each table but the last two), bars as wide as
    for slots methods and centred in their group, standard deviations above
    cap clipped with their top, asterisks where found marks a baseline, a
    note in a group no method has values for, and each set's value before
    registration in reference, if given, as a dashed line across its
    group."""
    width = GROUP / slots
    groups = len(next(iter(tables.values()))) - 2
    x = np.arange(groups)
    for slot, (label, color) in enumerate(methods):
        values = tables[label][:-2]
        means = np.nanmean(values, 1)
        sds = np.nanstd(values, 1, ddof=1)
        offsets = x - len(methods) * width / 2 + (slot + 0.5) * width
        ax.bar(offsets, means, width=width * 0.9, **bar_style(label, color))
        ax.errorbar(offsets, means, yerr=sds, fmt="none", color=paper_style.INK, lw=0.5)
        for offset, top, mark in zip(
            offsets, means + sds, found.get(label, [False] * groups), strict=True
        ):
            lines = (["*"] if mark else []) + (
                [f"$\\uparrow${top:.1f}"] if top > cap else []
            )
            if lines:
                ax.annotate(
                    "\n".join(lines),
                    (offset, min(top, cap)),
                    xytext=(0, 1),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=5,
                    linespacing=0.9,
                    color=paper_style.INK,
                    annotation_clip=False,
                )
    for center in x:
        if all(np.all(np.isnan(tables[label][center])) for label, _ in methods):
            ax.text(
                center,
                cap / 2,
                "No\nLandmarks",
                ha="center",
                va="center",
                fontsize=5.5,
                color=paper_style.MUTED,
            )
    if reference is not None:
        for center, value in zip(x, reference, strict=True):
            ax.plot(
                [center - GROUP / 2, center + GROUP / 2],
                [value, value],
                **UNREGISTERED_STYLE,
            )
    ax.set_ylim(0, cap)
    ax.set_xlim(-0.5, groups - 0.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def time_label(label: str, seconds: float, pairs: int) -> str:
    """seconds, written as about pairs times the whole seconds per pair if
    label's method is timed per pair."""
    total = f"{seconds:.0f}"
    if label not in design.PAIRWISE:
        return total
    return f"{total} $\\approx$ {pairs} $\\times$ {seconds / pairs:.0f}"


def draw_times(ax, methods, tables, slots, pairs, top):
    """Each method's mean training time per case, left to right, as a bar
    from TIME_FLOOR on a log axis leaving room above top for the labels,
    centred in the columns of slots methods, a pairwise one's labelled as
    pairs times its time per pair."""
    columns = np.arange(len(methods)) + (slots - len(methods)) / 2
    for column, (label, color) in zip(columns, methods, strict=True):
        seconds = float(np.mean(tables[label][-1]))
        ax.bar(
            column,
            seconds - TIME_FLOOR,
            bottom=TIME_FLOOR,
            width=0.8,
            **bar_style(label, color),
        )
        ax.annotate(
            time_label(label, seconds, pairs),
            (column, seconds),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=5,
            color=paper_style.MUTED,
        )
    ax.set_yscale("log")
    ax.set_ylim(TIME_FLOOR, TIME_HEADROOM * top)
    ax.minorticks_off()
    ax.set_xlim(-0.6, slots - 0.4)
    ax.set_xticks([])
    ax.set_ylabel("Training Time (s)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def draw_folding(ax, methods, tables, slots, top):
    """Each method's percentage of folded voxels, the mean over cases as a
    bar from feature_bars.FOLD_FLOOR and the worst case as a tick, on a log
    axis up to top, centred in the columns of slots methods."""
    floor = feature_bars.FOLD_FLOOR
    columns = np.arange(len(methods)) + (slots - len(methods)) / 2
    for column, (label, color) in zip(columns, methods, strict=True):
        folded = tables[label][-2]
        mean, worst = float(np.nanmean(folded)), float(np.nanmax(folded))
        if mean > floor:
            ax.bar(
                column,
                mean - floor,
                bottom=floor,
                width=0.8,
                **bar_style(label, color),
            )
        if worst > floor:
            ax.plot(column, worst, marker="_", ms=6, mew=0.8, color=paper_style.INK)
        ax.annotate(
            feature_bars.folded_label(mean),
            (column, max(mean, worst, floor)),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=5,
            color=paper_style.MUTED,
        )
    ax.set_yscale("log")
    ax.set_ylim(floor, top)
    ax.set_yticks([1e-4, 1e-2, 1], ["$10^{-4}$", "$10^{-2}$", "1"])
    ax.minorticks_off()
    ax.set_xlim(-0.6, slots - 0.4)
    ax.set_xticks([])
    ax.set_ylabel("Folded Voxels (\\%)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def tick_labels(inhalation: bool = False) -> list[str]:
    """Labels of the lung landmark sets, named as in the paper's methods,
    with Inhalation where it is evaluated."""
    labels = ["Direct", "Tracked\nForward", "Tracked\nReverse", "Exhalation"]
    return labels + ["Inhalation"] if inhalation else labels


def figure(
    rows, legend, pairs, cap=3.0, ylabel="Landmark Error (mm)", legend_columns=None
):
    """One row of values grouped by landmark set, training times and folded
    voxels per dataset, rows of (title, methods (label, colour), tables of
    each landmark set's value, the folded percentage and the training time
    (rows) by case (columns), found, tick labels and optionally each set's
    value before registration), on shared axes, with one legend of methods,
    the worst case and, if any row has them, values before registration, in
    legend_columns columns (one row by default); the pairwise methods'
    times are pairs times their time per pair."""
    paper_style.apply()
    slots = max(len(methods) for _, methods, *_ in rows)
    top = max(
        float(np.mean(tables[label][-1]))
        for _, methods, tables, *_ in rows
        for label, _ in methods
    )
    worst = max(
        float(np.nanmax(tables[label][-2]))
        for _, methods, tables, *_ in rows
        for label, _ in methods
    )
    fig = plt.figure(
        figsize=(paper_style.TEXT_WIDTH_IN, 2.2 * len(rows) + 0.4),
        layout="constrained",
    )
    subfigures = fig.subfigures(len(rows), 1) if len(rows) > 1 else [fig]
    references = [row[5] if len(row) > 5 else None for row in rows]
    for panel, (title, methods, tables, found, labels, *_), reference in zip(
        subfigures, rows, references, strict=True
    ):
        side = 0.16 * slots
        errors, times, folds = panel.subplots(1, 3, width_ratios=[5.0, side, side])
        draw_errors(errors, methods, tables, found, cap, slots, ylabel, reference)
        errors.set_xticks(np.arange(len(labels)), labels, fontsize=5.5)
        draw_times(times, methods, tables, slots, pairs, top)
        draw_folding(folds, methods, tables, slots, max(worst, 0.1) * 30)
        panel.suptitle(title, fontsize=7.5)
    fig.legend(
        handles=[handle(label, color) for label, color in legend]
        + [WORST_CASE]
        + ([UNREGISTERED] if any(r is not None for r in references) else []),
        ncol=legend_columns or len(legend) + 1 + any(r is not None for r in references),
        **LEGEND,
    )
    narrow_outlined(fig)
    return fig
