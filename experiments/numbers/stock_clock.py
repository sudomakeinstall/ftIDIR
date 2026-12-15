"""Training times at the stock GPU clock against the locked clock: for each run
retimed by `experiments/timing/retime.py --unlocked` into <stock_dir>, its time
there and in the study (pairwise runs: the median over the same pairs times
2N-3), their ratio, the median graphics clock while training, and ftIDIR's
speedup over each baseline at either clock.

Usage: uv run python -m experiments.numbers.stock_clock <stock_dir> [<numbers_dir>]
  (prints the table; writes <numbers_dir>/stock-clock.tex)
"""

# System
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.numbers.energy as energy_numbers
import experiments.numbers.paper as paper_numbers

FRAMES = {"dirlab": 10, "popi": 10, "ccta": 20}
LABELS = {run: label for label, run, _ in design.METHODS}


def label_of(run: str) -> str:
    """Method label of a run name; DIR-Lab's ftIDIR is its tuning run."""
    if run in LABELS:
        return LABELS[run]
    return "ftIDIR"


def seconds(run: pl.Path, pairs: list[str], frame_count: int) -> float:
    """Training time of run, pairwise runs charged 2N-3 times the median of
    pairs."""
    if not pairs:
        return dirlab_runs.read_json(run / "metrics.json")["train_seconds"]
    times = [
        dirlab_runs.read_json(run / pair / "metrics.json")["train_seconds"]
        for pair in pairs
    ]
    return design.pairs_charged(frame_count) * float(np.median(times))


def clock(run: pl.Path) -> float:
    """Median graphics clock of run's samples while training."""
    paths = list(run.glob("gpu.csv")) + list(run.glob("pair_*/gpu.csv"))
    rows = [r for path in paths for r in energy_numbers.samples(path)]
    return float(np.median([int(r[0]) for r in rows])) if rows else np.nan


def collect(stock_dir: pl.Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per dataset and method label: locked and stock seconds and clock."""
    found = {}
    for run in sorted(stock_dir.glob("*/*/*")):
        dataset, subject, name = run.relative_to(stock_dir).parts
        pairs = sorted(p.parent.name for p in run.glob("pair_*/metrics.json"))
        if not pairs and not (run / "metrics.json").exists():
            continue
        study_run = design.PROJECTS / dataset / subject / name
        found.setdefault(dataset, {})[label_of(name)] = {
            "locked": seconds(study_run, pairs, FRAMES[dataset]),
            "stock": seconds(run, pairs, FRAMES[dataset]),
            "mhz": clock(run),
        }
    return found


def report(found: dict[str, dict[str, dict[str, float]]]) -> str:
    lines = []
    for dataset, methods in found.items():
        lines.append(
            f"{dataset}\n{'method':<26}{'locked s':>10}{'stock s':>10}"
            f"{'ratio':>7}{'MHz':>7}{'speedup locked':>16}{'stock':>7}"
        )
        ft = methods.get("ftIDIR")
        for label in design.SHOWN:
            if label not in methods:
                continue
            m = methods[label]
            row = (
                f"{label:<26}{m['locked']:>10.0f}{m['stock']:>10.0f}"
                f"{m['stock'] / m['locked']:>7.2f}{m['mhz']:>7.0f}"
            )
            if ft and label != "ftIDIR":
                row += (
                    f"{m['locked'] / ft['locked']:>16.1f}"
                    f"{m['stock'] / ft['stock']:>7.1f}"
                )
            lines.append(row)
        lines.append("")
    return "\n".join(lines)


def mhz(value: float) -> str:
    return f"{value:,.0f}".replace(",", "{,}")


def values(found: dict[str, dict[str, dict[str, float]]]) -> dict[str, str]:
    """\\val keys: ftIDIR's speedup over Temporal-IDIR per dataset at either
    clock, and over datasets the range of stock over locked time and of the
    stock clock, for ftIDIR and for both Temporal-IDIRs."""
    out = {}
    temporals = ["Temporal-IDIR", design.TEMPORAL_NO_CHAIN]
    for dataset, methods in found.items():
        ft, temporal = methods["ftIDIR"], methods["Temporal-IDIR"]
        for clock_name in ["locked", "stock"]:
            speedup = temporal[clock_name] / ft[clock_name]
            out[f"{dataset}/{clock_name}-clock/speedup"] = f"{speedup:.0f}"
    for key, labels in [("ftidir", ["ftIDIR"]), ("temporal", temporals)]:
        runs = [m[label] for m in found.values() for label in labels]
        ratios = [run["stock"] / run["locked"] for run in runs]
        out[f"stock-clock/{key}/ratio"] = paper_numbers.span_of(
            ratios, lambda r: f"{r:.2f}"
        )
        out[f"stock-clock/{key}/mhz"] = paper_numbers.span_of(
            [run["mhz"] for run in runs], mhz
        )
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    found = collect(pl.Path(argv[0]).expanduser())
    print(report(found))
    if len(argv) > 1:
        text = paper_numbers.definitions(values(found), [], "numbers/stock_clock.py")
        (pl.Path(argv[1]) / "stock-clock.tex").write_text(text)


if __name__ == "__main__":
    main()
