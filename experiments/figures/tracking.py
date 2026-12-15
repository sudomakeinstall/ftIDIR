"""The tracked grids of experiments/figures/readme_animation.py for the paper,
one row per dataset: the moving and the fixed image, then the moving image
warped by each method, tracked through every frame in between, under its grid.
POPI from end inspiration to end expiration on the coronal slice of
experiments/common/popi_slice.py; cardiac CTA from ED to ES on the four-chamber
view.

Usage: uv run python -m experiments.figures.tracking <popi_dir> <data_dir> \
         <manifest> <subject> <out.pdf>
"""

# System
import pathlib as pl
import sys

# Third Party
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch as t

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.paper_style as paper_style
import experiments.common.popi_runs as popi_runs
import experiments.common.popi_slice as popi_slice
import experiments.figures.readme_animation as readme_animation

# Inches: row label margin, gap after the images registered, right margin,
# column title and gap between stacked rows
LABEL_IN, GAP_IN, RIGHT_IN, TITLE_IN, ROW_GAP_IN = 0.3, 0.06, 0.02, 0.26, 0.04
GRID_LINE_PT = 0.3
IMAGE_CMAP = matplotlib.colormaps["gray"]
TITLE_PT, LABEL_PT = 6.5, 6
# Columns before the methods' warped images
REGISTERED = ["Moving", "Fixed"]


def column_title(label: str) -> str:
    """label on two lines where it is too long for a column of six methods:
    after Temporal- or before a parenthesis."""
    return label.replace("Temporal-", "Temporal-\n").replace(" (", "\n(")


def image_width(columns: int) -> float:
    return (paper_style.TEXT_WIDTH_IN - LABEL_IN - GAP_IN - RIGHT_IN) / columns


def image_height(panel: np.ndarray, columns: int, aspect: float) -> float:
    rows, cols = panel.shape
    return image_width(columns) * rows * aspect / cols


def row_label(fig, label: str, top: float, image_h: float):
    """label beside a row of panels top inches down the figure."""
    width, height = fig.get_size_inches()
    fig.text(
        LABEL_IN / 2 / width,
        1 - (top + image_h / 2) / height,
        label,
        rotation=90,
        ha="center",
        va="center",
        fontsize=LABEL_PT,
        linespacing=1.4,
    )


def draw_row(fig, row, sources, top, image_h, window, lines, aspect, titled):
    """A row of panels top inches down the figure, within window, each
    method's under the moving image's grid lines, the columns
    titled if titled."""
    width, height = fig.get_size_inches()
    rows, cols = row[0].shape
    image_w = image_width(len(row))
    shown = len(REGISTERED)
    for c, panel in enumerate(row):
        left = LABEL_IN + c * image_w + (GAP_IN if c >= shown else 0)
        overlap = popi_slice.OVERLAP
        ax = fig.add_axes(
            (left / width, 1 - (top + image_h + overlap) / height,
             (image_w + overlap) / width, (image_h + overlap) / height)
        )  # fmt: skip
        ax.imshow(
            panel,
            cmap=IMAGE_CMAP.with_extremes(bad="black"),
            vmin=window[0],
            vmax=window[1],
            aspect=aspect,
        )
        if c >= shown:
            readme_animation.draw_grid(ax, sources[c - shown], lines, GRID_LINE_PT)
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_axis_off()
        if titled:
            title = [*REGISTERED, *map(design.display, readme_animation.ORDER)][c]
            ax.set_title(column_title(title), fontsize=TITLE_PT, pad=3)


def figure(rows: list[tuple]):
    """The rows stacked at the text width, the columns titled above the
    first: for each row (panels, sources, label, window, lines, aspect),
    the panels the moving, fixed and warped images, the sources each
    method's in-plane positions its pixels came from, and aspect the height
    of a pixel over its width."""
    paper_style.apply()
    columns = len(rows[0][0])
    heights = [image_height(row[0][0], columns, row[-1]) for row in rows]
    height = TITLE_IN + sum(heights) + ROW_GAP_IN * (len(rows) - 1)
    fig = plt.figure(figsize=(paper_style.TEXT_WIDTH_IN, height))
    top = TITLE_IN
    for r, (row, image_h) in enumerate(zip(rows, heights, strict=True)):
        panels, sources, label, window, lines, aspect = row
        row_label(fig, label, top, image_h)
        draw_row(
            fig, panels, sources, top, image_h, window, lines, aspect, r == 0
        )  # fmt: skip
        top += image_h + ROW_GAP_IN
    return fig


def row_label_text(dataset: str, moving: str, fixed: str) -> str:
    return f"{dataset}\n$\\mathrm{{{moving}}} \\to \\mathrm{{{fixed}}}$"


def row(found, label: str, window, aspect: float) -> tuple:
    """A row of figure from readme_animation's frames of the moving and fixed
    image."""
    lines = readme_animation.grid_lines(found[0][1][0], readme_animation.GRID_CELLS)
    grid, sources = found[1]
    fixed, (moving, *warped) = grid[0][0], grid[1]
    return [moving, fixed, *warped], sources, label, window, lines, aspect


def popi(popi_dir: pl.Path, data_dir: pl.Path) -> tuple:
    """POPI's row from end inspiration to end expiration."""
    case = popi_slice.CASE
    phase = popi_runs.EXPIRATION.get(case, popi_runs.DEFAULT_EXPIRATION)
    found, _, aspect = readme_animation.popi_frames(
        popi_dir, data_dir, case, [0, phase]
    )
    label = row_label_text("POPI", "EI", "EE")
    return row(found, label, readme_animation.POPI_WINDOW, aspect)


def ccta(manifest: pl.Path, subject: str) -> tuple:
    """A CCTA subject's row from ED to ES."""
    es = next(s.es for s in ccta_runs.read_subjects(manifest) if s.name == subject)
    found, _ = readme_animation.ccta_frames(manifest, subject, [0, es])
    label = row_label_text("CCTA", "ED", "ES")
    return row(found, label, readme_animation.CCTA_WINDOW, 1.0)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    popi_dir, data_dir, manifest, subject, out = argv
    with t.no_grad():
        rows = [
            popi(pl.Path(popi_dir).expanduser(), pl.Path(data_dir).expanduser()),
            ccta(pl.Path(manifest), subject),
        ]
    figure(rows).savefig(out)


if __name__ == "__main__":
    main()
