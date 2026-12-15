"""README animations comparing the methods over one cycle: frame t (top) and
the first frame warped to t by each method (middle), both under the first
frame's grid as each method's own inference tracks it to t through every frame
in between, where it cuts the plane, and their difference (bottom), with each
method's training time beneath. POPI on the coronal slice and lung crop of
experiments/common/popi_slice.py; cardiac CTA on the four-chamber view of a
held-out subject. Written as lossy animated WebP, which unlike GIF keeps the
antialiased text and grid without a 256-colour palette.

Usage: uv run python -m experiments.figures.readme_animation popi <popi_dir> \\
         <data_dir> <out.webp>
       uv run python -m experiments.figures.readme_animation ccta <manifest> \\
         <subject> <out.webp>
e.g.   uv run python -m experiments.figures.readme_animation popi \\
         ~/projects/2027-midl/popi ~/datasets/POPI/prepared assets/popi.webp
"""

# System
import pathlib as pl
import sys

# Third Party
import matplotlib.backends.backend_agg
import matplotlib.figure
import matplotlib.patches
import matplotlib.path
import numpy as np
import PIL.Image
import torch as t

import experiments.common.cine as cine

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.paper_style as paper_style
import experiments.common.popi_slice as popi_slice
import experiments.common.routes as routes
from ftidir import config, geometry, io

# Label, run and whether the method trains one network per pair, in the order
# the methods appeared
METHODS = [m for m in design.METHODS if m[0] != design.BEFORE_TUNING]
ORDER = [label for label, *_ in METHODS]
PANEL_WIDTH_IN = 1.9
# Left margin for the row labels
LABEL_IN = 0.3
HEADER_IN = 0.3
GAP_IN = 0.03
FOOTER_IN = 0.6
# Heights in the footer, from its top and bottom
TIMES_IN = 0.14
BRACE_IN = 0.26
TICK_IN = 0.1
CAPTION_IN = 0.14
# Pad at each side of a method column's bar and label, and the brace's ends
INSET_IN = 0.05
# Bar thickness, and the gap between a bar and its time
BAR_IN = 0.1
MARGIN_IN = 0.05
DPI = 100
GRID_CELLS = 21
TITLE_PT = 11
TEXT_PT = 10
WEBP_QUALITY = 85
GRID_LINE = {"linewidth": 0.5, "alpha": 0.8, "snap": False}
ROW_LABELS = ["Frame $t$", "$t_0$ Warped to $t$", "Difference"]
# Axes fraction of the first frame's label from its panel's lower left corner
START_LABEL_AT = (0.03, 0.03)
POPI_WINDOW = (-1000, 200)
POPI_DIFFERENCE_HU = popi_slice.DIFFERENCE_HU
POPI_PHASE_MS = 200
CCTA_WINDOW = (-25.0, 425.0)
# One cardiac cycle per second
CCTA_CYCLE_MS = 1000
SURFACE = "#000000"
INK = "#ffffff"
INK_SECONDARY = "#c3c2b7"
WARP_GRID_COLOR = "#eb6834"
CCTA_DIFFERENCE_HU = 400


def rgb(fig: matplotlib.figure.Figure, dpi: int) -> np.ndarray:
    canvas = matplotlib.backends.backend_agg.FigureCanvasAgg(fig)
    fig.set_dpi(dpi)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def text_width_in(label: str, fontsize: float) -> float:
    """Width in inches of label set at fontsize."""
    fig = matplotlib.figure.Figure()
    canvas = matplotlib.backends.backend_agg.FigureCanvasAgg(fig)
    found = fig.text(0, 0, label, fontsize=fontsize)
    return found.get_window_extent(canvas.get_renderer()).width / fig.dpi


def grid(frame: np.ndarray, start: np.ndarray, warped: list) -> list[list]:
    """Frame t once per column (top), the start and its image warped by each
    method (middle), and the top minus the middle (bottom)."""
    middle = [start, *warped]
    return [[frame] * len(middle), middle, [frame - m for m in middle]]


def grid_levels(values: np.ndarray, spacing: float) -> np.ndarray:
    """Multiples of spacing within the finite values' range."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.array([])
    first, last = np.ceil(finite.min() / spacing), np.floor(finite.max() / spacing)
    return np.arange(first, last + 1) * spacing


def grid_spacing(sources: np.ndarray, cells: int) -> float:
    """The spacing in mm that fits cells across the width of the first
    frame's pixel positions (rows by cols by 2)."""
    pitch = np.nanmedian(np.abs(np.diff(sources[..., 1], axis=1)))
    return float(pitch * sources.shape[1] / cells)


def grid_lines(sources: np.ndarray, cells: int) -> list[np.ndarray]:
    """The first frame's grid: the levels of each in-plane position (mm),
    cells across its width, within its own pixel positions (rows by cols by
    2), so a method's diverging positions add no lines."""
    spacing = grid_spacing(sources, cells)
    return [grid_levels(sources[..., axis], spacing) for axis in range(2)]


def draw_grid(
    ax,
    sources: np.ndarray,
    lines: list[np.ndarray],
    linewidth: float = GRID_LINE["linewidth"],
):
    """The first frame's grid lines as contours of the in-plane position, in
    mm, that each pixel came from (rows by cols by 2)."""
    for axis, levels in enumerate(lines):
        values = sources[..., axis]
        if levels.size:
            ax.contour(
                np.ma.masked_invalid(values),
                levels=levels,
                colors=[WARP_GRID_COLOR],
                linewidths=linewidth,
                alpha=GRID_LINE["alpha"],
                linestyles="solid",
            ).set_snap(False)


def render(
    panels: list[list[np.ndarray]],
    sources: list[np.ndarray],
    labels: tuple[str, str],
    times: list[tuple[float, str]],
    window: tuple[float, float],
    difference: float,
    lines: list[np.ndarray],
    aspect: float = 1.0,
) -> matplotlib.figure.Figure:
    """One GIF frame on black: the images in the window, the differences
    within +/- difference (last row), headed by the frame's labels and the
    methods, the rows labelled, each method's images under the first frame's
    grid lines, from the in-plane positions its pixels came from, with its
    training time beneath as a bar, under a brace; aspect is the height of a
    pixel over its width."""
    rows, cols = panels[0][0].shape
    height = PANEL_WIDTH_IN * rows * aspect / cols
    columns, last = len(panels[0]), len(panels) - 1
    total = HEADER_IN + len(panels) * height + last * GAP_IN + FOOTER_IN
    width = LABEL_IN + PANEL_WIDTH_IN * columns
    fig = matplotlib.figure.Figure(figsize=(width, total), facecolor=SURFACE)
    text = dict(fontsize=TEXT_PT, ha="center", va="center")

    def x(column: float) -> float:
        """Figure fraction of a column position, 0 its left edge."""
        return (LABEL_IN + column * PANEL_WIDTH_IN) / width

    for r, row in enumerate(panels):
        bottom = FOOTER_IN + (last - r) * (height + GAP_IN)
        fig.text(
            LABEL_IN / 2 / width,
            (bottom + height / 2) / total,
            ROW_LABELS[r],
            color=INK,
            rotation=90,
            **text,
        )
        for c, panel in enumerate(row):
            ax = fig.add_axes(
                [x(c), bottom / total, PANEL_WIDTH_IN / width, height / total]
            )
            vmin, vmax = window if r < last else (-difference, difference)
            ax.imshow(panel, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect)
            ax.set_axis_off()
            if r < last and c > 0:
                draw_grid(ax, sources[c - 1], lines)
            ax.set_xlim(-0.5, cols - 0.5)
            ax.set_ylim(rows - 0.5, -0.5)
            if r == 0:
                ax.set_title(
                    [labels[0], *map(design.display, ORDER)][c],
                    color=INK,
                    fontsize=TITLE_PT,
                    pad=3,
                )
            if r == 1 and c == 0:
                ax.text(
                    *START_LABEL_AT,
                    "$t_0$",
                    color=INK,
                    transform=ax.transAxes,
                    bbox={"facecolor": SURFACE, "linewidth": 0, "pad": 1.5},
                    **text | {"ha": "left", "va": "bottom"},
                )
    row_y = (FOOTER_IN - TIMES_IN) / total
    fig.text(x(0.5), row_y, labels[1], color=INK, **text)
    inset = INSET_IN / width
    lengths = bar_lengths([seconds for seconds, _ in times])
    longest = times[int(np.argmax(lengths))][1]
    clear = MARGIN_IN + text_width_in(longest, TEXT_PT)
    bar_span = (PANEL_WIDTH_IN - 2 * INSET_IN - clear) / width
    for c, (length, (_, time)) in enumerate(zip(lengths, times, strict=True), 1):
        left = x(c) + inset
        end = left + length * bar_span + MARGIN_IN / width
        baseline = row_y - BAR_IN / total / 2
        fig.text(
            end,
            baseline,
            time,
            color=INK,
            **text | {"ha": "left", "va": "baseline"},
        )
        fig.add_artist(
            matplotlib.patches.Rectangle(
                (left, baseline),
                length * bar_span,
                BAR_IN / total,
                color=INK,
                linewidth=0,
            )
        )
    brace(
        fig, LABEL_IN + PANEL_WIDTH_IN + INSET_IN, width - INSET_IN, BRACE_IN, TICK_IN
    )
    fig.text(
        x((1 + columns) / 2),
        CAPTION_IN / total,
        "Training Time",
        color=INK_SECONDARY,
        **text,
    )
    return fig


def frame_labels(frame_count: int) -> list[tuple[str, str]]:
    """Each frame's header, its time in percent of the cycle, and the label
    of its difference from the first frame."""
    found = []
    for k in range(frame_count):
        percent = round(100 * k / frame_count)
        found.append((f"$t = {percent}\\%$", f"$t_{{{percent}}} - t_0$"))
    return found


def write_webp(frames: list[np.ndarray], out: pl.Path, duration_ms: int):
    images = [PIL.Image.fromarray(frame) for frame in frames]
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        quality=WEBP_QUALITY,
        method=6,
    )


def training_time(run: pl.Path, pairwise: bool, frame_count: int):
    """Seconds to train a run and its label: a pairwise run's median pair
    time times design.pairs_charged, as in the paper."""
    if not pairwise:
        seconds = dirlab_runs.read_json(run / "metrics.json")["train_seconds"]
        return seconds, f"{seconds:,.0f} s"
    return pairwise_time(
        dirlab_runs.pair_seconds(run), design.pairs_charged(frame_count)
    )


def pairwise_time(pair_seconds: float, pairs: int) -> tuple[float, str]:
    seconds = pair_seconds * pairs
    return seconds, f"{seconds:,.0f} s ({pairs} × {pair_seconds:,.0f} s)"


def bar_lengths(seconds: list[float]) -> np.ndarray:
    """Each training time as a fraction of the longest."""
    return np.asarray(seconds) / max(seconds)


def brace(fig, left: float, right: float, y: float, height: float):
    """A curly brace opening upwards across left to right, its point at
    height y, in inches."""
    path = matplotlib.path.Path
    middle, arm, r = (left + right) / 2, y + height / 2, height / 2
    vertices, codes = [], []
    for start, end, sign in [(left, middle, 1), (right, middle, -1)]:
        vertices += [
            (start, y + height),
            (start, arm),
            (start, arm),
            (start + sign * r, arm),
            (end - sign * r, arm),
            (end, arm),
            (end, arm),
            (end, y),
        ]
        codes += [path.MOVETO] + [path.CURVE4] * 3 + [path.LINETO]
        codes += [path.CURVE4] * 3
    fig.add_artist(
        matplotlib.patches.PathPatch(
            path(vertices, codes),
            transform=fig.dpi_scale_trans,
            facecolor="none",
            edgecolor=INK_SECONDARY,
            linewidth=0.8,
        )
    )


def popi_frames(
    popi_dir: pl.Path, data_dir: pl.Path, case: str, phases: list[int] | None = None
):
    """Grids of every phase, or of the given phases, on the case figure's
    coronal slice and lung crop, top up, each with the methods' sources; each
    method's training time; and the height over the width of a pixel."""
    case_data = data_dir / case
    frames = io.read_frames(case_data / "image.nii.gz")
    shape, size = frames[0].array.shape, frames[0].voxel_size_zyx
    truth = popi_slice.read_landmarks(case_data, frames[0])
    row = int(round(truth[0, int(np.argmax(np.ptp(truth[:, :, 0], 0))), 1]))
    lungs = io.read_image(case_data / "mask" / "0.nii.gz").array[:, row, :]
    (z0, z1), (x0, x1) = popi_slice.lungs_crop(lungs, size)
    z = slice(max(0, int(z0)), min(shape[0], int(np.ceil(z1)) + 1))
    x = slice(max(0, int(x0)), min(shape[2], int(np.ceil(x1)) + 1))
    runs = [popi_dir / case / run for _, run, _ in METHODS]
    fields = [popi_slice.method_field(run) for run in runs]
    times = [
        training_time(run, pairwise, len(frames))
        for run, (_, _, pairwise) in zip(runs, METHODS, strict=True)
    ]
    coords = popi_slice.slice_coords(shape, row)
    images = [frame.tensor() for frame in frames]

    def plane(image: t.Tensor, at: t.Tensor) -> np.ndarray:
        found = geometry.sample(image, at).numpy().reshape(shape[0], shape[2])
        return np.flipud(found[z, x])

    def sources(at: t.Tensor) -> np.ndarray:
        voxels = geometry.unit_to_voxels(at, shape).numpy()
        mm = (voxels[:, [0, 2]] - [z.start, x.start]) * size[[0, 2]]
        return np.flipud(mm.reshape(shape[0], shape[2], 2)[z, x])

    start = plane(images[0], coords)
    found = []
    for k in range(len(frames)) if phases is None else phases:
        back = routes.frames_between(k, 0, len(frames), sequential=True)
        at_device = coords.to(popi_slice.DEVICE)
        origins = [routes.follow(f, back, at_device).cpu() for f in fields]
        warped = [plane(images[0], at) for at in origins]
        found.append(
            (
                grid(plane(images[k], coords), start, warped),
                [sources(at) for at in origins],
            )
        )
    return found, times, size[0] / size[2]


def ccta_frames(manifest: pl.Path, subject: str, frames: list[int] | None = None):
    """Grids of every frame, or of the given frames, on the four-chamber view,
    each as in popi_frames, and each method's training time."""
    study = config.load_study(manifest)
    sequence = cine.Sequence(study, subject, design.RUNS["ftIDIR"])
    rows, cols = sequence.window("4ch")
    view = sequence.planes["4ch"]
    coords = sequence.plane_coords(view, rows, cols)
    outside = ~cine.in_volume(coords)

    def plane(image: t.Tensor, at: t.Tensor) -> np.ndarray:
        found = geometry.sample(image, at).masked_fill(outside, t.nan)
        return found.cpu().numpy().reshape(len(rows), len(cols))

    def sources(at: t.Tensor) -> np.ndarray:
        mm = view.offsets(sequence.to_points(at)) - [rows[0], cols[0]]
        mm[outside.cpu().numpy().reshape(-1)] = np.nan
        return mm.reshape(len(rows), len(cols), 2)

    subject_dir = study.out_dir.expanduser() / subject
    fields, times = [], []
    for _, run, pairwise in METHODS:
        fields.append(popi_slice.method_field(subject_dir / run, sequence.device))
        times.append(training_time(subject_dir / run, pairwise, sequence.frame_count))
    start = plane(sequence.images[0], coords)
    found = []
    for k in range(sequence.frame_count) if frames is None else frames:
        back = routes.frames_between(k, 0, sequence.frame_count, sequential=True)
        origins = [routes.follow(f, back, coords) for f in fields]
        warped = [plane(sequence.images[0], at) for at in origins]
        found.append(
            (
                grid(plane(sequence.images[k], coords), start, warped),
                [sources(at) for at in origins],
            )
        )
    return found, times


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    mode, first, second, out = argv
    first, out = pl.Path(first).expanduser(), pl.Path(out)
    paper_style.apply()
    with t.no_grad():
        if mode == "popi":
            found, times, aspect = popi_frames(
                first, pl.Path(second).expanduser(), popi_slice.CASE
            )
            window, difference = POPI_WINDOW, POPI_DIFFERENCE_HU
            frame_ms = POPI_PHASE_MS
        else:
            (found, times), aspect = ccta_frames(first, second), 1.0
            window, difference = CCTA_WINDOW, CCTA_DIFFERENCE_HU
            frame_ms = round(CCTA_CYCLE_MS / len(found))
    lines = grid_lines(found[0][1][0], GRID_CELLS)
    frames = [
        rgb(
            render(panels, sources, labels, times, window, difference, lines, aspect),
            DPI,
        )
        for (panels, sources), labels in zip(
            found, frame_labels(len(found)), strict=True
        )
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    write_webp(frames, out, frame_ms)


if __name__ == "__main__":
    main()
