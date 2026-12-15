"""The landmark error of each method on DIR-Lab and POPI as a LaTeX table: the
mean and standard deviation over cases of each landmark set of
experiments/figures/results.py, with the same significance marks against
ftIDIR.

Usage: uv run python -m experiments.tables.landmarks <projects_dir> <out.tex>
"""

# System
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.popi_runs as popi_runs
import experiments.figures.results as results_figure

COLUMNS = ["Direct", "Tracked Forward", "Tracked Reverse", "Exhalation", "Inhalation"]


def cell(values: np.ndarray, differs: bool) -> str:
    """Mean $\\pm$ SD over the cases having a value, starred if differs; a
    dash if none has one."""
    values = values[~np.isnan(values)]
    if not values.size:
        return "--"
    mark = "$^*$" if differs else ""
    return f"{np.mean(values):.2f} $\\pm$ {np.std(values, ddof=1):.2f}{mark}"


def rows(tables: dict[str, np.ndarray], found: dict) -> list[str]:
    """A line per method shown, with a cell per landmark set of COLUMNS."""
    lines = []
    for label in design.SHOWN:
        table = tables[label][:-2]
        marks = found.get(label, np.zeros(len(table), bool))
        cells = [cell(table[i], marks[i]) for i in range(len(table))]
        cells += ["--"] * (len(COLUMNS) - len(cells))
        lines.append(f"{design.display(label)} & " + " & ".join(cells) + " \\\\")
    return lines


def table(datasets: dict[str, tuple[dict, dict]]) -> str:
    """Methods in a block per dataset, a column per landmark set."""
    lines = [
        "\\begin{tabular}{l" + "r" * len(COLUMNS) + "}",
        "\\toprule",
        "Method & " + " & ".join(COLUMNS) + " \\\\",
    ]
    for name, (tables, found) in datasets.items():
        lines += [
            "\\midrule",
            f"\\multicolumn{{{len(COLUMNS) + 1}}}{{l}}{{\\emph{{{name}}}}} \\\\",
            *rows(tables, found),
        ]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    projects = pl.Path(argv[0]).expanduser()
    _, _, dirlab_tables, dirlab_found, _ = results_figure.dirlab_row(
        projects / "dirlab"
    )
    _, _, popi_tables, popi_found, _ = popi_runs.row(projects / "popi")
    datasets = {
        "DIR-Lab (development)": (dirlab_tables, dirlab_found),
        "POPI": (popi_tables, popi_found),
    }
    pl.Path(argv[1]).write_text(table(datasets))


if __name__ == "__main__":
    main()
