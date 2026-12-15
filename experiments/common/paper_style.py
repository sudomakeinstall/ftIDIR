"""Matplotlib settings shared by the paper's figures: Computer Modern through
LaTeX at the paper's caption size, with recessive axes and grid."""

# Third Party
import matplotlib as mpl

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
TEXT_WIDTH_IN = 6.3


def apply():
    mpl.use("pdf")
    mpl.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
        }
    )
