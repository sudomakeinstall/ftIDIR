"""The folding and smoothness of each method's registrations on DIR-Lab, POPI
and cardiac CTA as a LaTeX table, in two blocks: direct, from frame 0 to every
other frame (folding.json, as experiments/common/dirlab_runs.pair_folding), and
between consecutive frames around the cycle (folding_steps.json), both in both
directions. Each cell gives the mean over subjects and, in parentheses, the
worst subject, of the percentage of mask voxels folded and of the standard
deviation of the log Jacobian determinant (clamped as in Learn2Reg;
ftidir.folding.stats).

Usage: uv run python -m experiments.tables.smoothness <projects_dir> \
         <ccta_manifest> <out.tex>
"""

# System
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.ccta_runs as ccta_runs
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.popi_runs as popi_runs
import experiments.figures.results as results_figure
import experiments.numbers.paper as paper_numbers
from ftidir.cli import consistency as consistency_cli

FOLDED = "folded_fraction"
SD = "sd_log_det"
BLOCKS = {"direct": "From EI (ED)", "steps": "Consecutive Phases"}


def run_values(run: pl.Path, frame_count: int) -> dict[str, dict[str, float]]:
    """Mean folded percentage and SD of log det J of run, by block."""
    steps_path = consistency_cli.own_path(run, "folding_steps")
    steps = dirlab_runs.read_json(steps_path) if steps_path.exists() else []
    return {
        "direct": {
            FOLDED: 100 * dirlab_runs.pair_mean(run, frame_count - 1, FOLDED),
            SD: dirlab_runs.pair_mean(run, frame_count - 1, SD),
        },
        "steps": {
            FOLDED: 100 * float(np.mean([d[FOLDED] for d in steps]))
            if steps
            else np.nan,
            SD: float(np.mean([d[SD] for d in steps])) if steps else np.nan,
        },
    }


def dirlab(dirlab_dir: pl.Path) -> dict[str, list[dict]]:
    """Each method's values per DIR-Lab case."""
    case_dirs = dirlab_runs.case_folders(dirlab_dir)
    return {
        label: [run_values(d / run, design.PHASES) for d in case_dirs]
        for label, run, _ in results_figure.dirlab_runs_of(dirlab_dir)
    }


def popi(popi_dir: pl.Path) -> dict[str, list[dict]]:
    """Each method's values per POPI case every method has finished."""
    _, cases = popi_runs.collect(popi_dir)
    return {
        label: [run_values(popi_dir / case / run, design.PHASES) for case in cases]
        for label, run, _ in design.METHODS
    }


def ccta(manifest: pl.Path) -> dict[str, list[dict]]:
    """Each method's values per cardiac CTA subject every method has
    finished."""
    _, finished, _ = ccta_runs.collect(manifest)
    found = {label: [] for label, *_ in design.METHODS}
    for subject in ccta_runs.read_subjects(manifest):
        if subject.name not in finished:
            continue
        for label, run, _ in design.METHODS:
            found[label].append(run_values(subject.run(run), subject.frame_count))
    return found


def cell(values: list[float], key: str) -> str:
    """Mean (worst) of values, folding in percent without its sign."""
    pair = (np.mean(values), np.max(values))
    if key == FOLDED:
        mean, worst = (paper_numbers.percent(v).removesuffix("\\%") for v in pair)
    else:
        mean, worst = (f"{v:.2f}" for v in pair)
    return f"{mean} ({worst})"


def table(datasets: dict[str, dict[str, list[dict]]]) -> str:
    """Methods in a block per dataset; columns, each block of BLOCKS by
    folded percentage and SD of log det J."""
    columns = 2 * len(BLOCKS)
    lines = [
        "\\begin{tabular}{l" + "r" * columns + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{title}}}" for title in BLOCKS.values())
        + " \\\\",
        "".join(
            f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(BLOCKS))
        ),
        "Method & "
        + " & ".join(["Folded (\\%)", "SD $\\log\\det J$"] * len(BLOCKS))
        + " \\\\",
    ]
    for name, found in datasets.items():
        lines += [
            "\\midrule",
            f"\\multicolumn{{{columns + 1}}}{{l}}{{\\emph{{{name}}}}} \\\\",
        ]
        for label in design.SHOWN:
            cells = [
                cell([v[block][key] for v in found[label]], key)
                for block in BLOCKS
                for key in (FOLDED, SD)
            ]
            lines.append(f"{design.display(label)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    projects = pl.Path(argv[0])
    datasets = {
        "DIR-Lab": dirlab(projects / "dirlab"),
        "POPI": popi(projects / "popi"),
        "CCTA": ccta(pl.Path(argv[1])),
    }
    pl.Path(argv[2]).write_text(table(datasets))


if __name__ == "__main__":
    main()
