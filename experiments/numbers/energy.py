"""Power draw and energy of training Temporal-IDIR and ftIDIR once per study,
from the energy-metered runs of experiments/timing/retime.py
(<energy_dir>/[repeat-*/]<dataset>/<subject>/<method>/metrics.json): the
energy counted by the GPU and CPU package, the GPU's mean power, and the ratio
of Temporal-IDIR's energy to ftIDIR's, as medians over runs.

A Temporal-IDIR run that throttled has its GPU energy estimated from the power
sampled before throttling (<energy_dir>/throttled/<dataset>-temporal-gpu.csv),
extended to the study's median training time and scaled by the ratio of energy
counter to sampled power of Temporal-IDIR's measured run on the other dataset;
its CPU energy follows that run's power. Estimates are marked *.

Usage: uv run python -m experiments.numbers.energy <energy_dir> [<numbers_dir>]
  (prints a summary; writes <numbers_dir>/energy.tex)
"""

# System
import csv
import json
import pathlib as pl
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.numbers.paper as paper_numbers
import experiments.timing.gpu_gate as gpu_gate

TRAINING_WATTS = 150.0
TEMPORAL = "temporal_idir_weighted_taylor"
METHODS = {TEMPORAL: "temporal", "ftidir": "ftidir"}
DATASETS = ["popi", "ccta"]


def run_energy(metrics: dict) -> dict:
    """Seconds, GPU joules, and GPU plus CPU joules of one run."""
    gpu = metrics["train_gpu_joules"]
    return {
        "seconds": metrics["train_seconds"],
        "gpu": gpu,
        "total": gpu + metrics["train_cpu_joules"],
        "estimated": float(metrics.get("estimated", False)),
    }


def samples(path: pl.Path) -> list[list[str]]:
    """Rows of a gpu_gate sample file (gpu_gate.QUERY) while training, power
    above TRAINING_WATTS."""
    rows = [[f.strip() for f in row] for row in csv.reader(path.open()) if row]
    return [
        r for r in rows if r[0].isdigit() and float(r[gpu_gate.POWER]) > TRAINING_WATTS
    ]


def unthrottled_watts(rows: list[list[str]]) -> list[float]:
    """Power of the samples before the first throttled one."""
    watts = []
    for row in rows:
        if gpu_gate.throttled(row, gpu_gate.expected_mhz()):
            break
        watts.append(float(row[gpu_gate.POWER]))
    return watts


def counter_ratio(run_dir: pl.Path) -> float:
    """Mean power by the energy counter over mean sampled power."""
    metrics = json.loads((run_dir / "metrics.json").read_text())
    counter = metrics["train_gpu_joules"] / metrics["train_seconds"]
    sampled = np.mean([float(r[gpu_gate.POWER]) for r in samples(run_dir / "gpu.csv")])
    return counter / float(sampled)


def estimate(watts: list[float], seconds: float, reference: pl.Path) -> dict:
    """Metrics of a throttled run: its unthrottled power, at their mean (low)
    or the last minute's (high) for the rest of seconds, averaged and scaled
    by the reference run's counter_ratio; CPU at the reference's power."""
    low = float(np.mean(watts)) * seconds
    high = sum(watts) + float(np.mean(watts[-60:])) * (seconds - len(watts))
    known = json.loads((reference / "metrics.json").read_text())
    cpu_watts = known["train_cpu_joules"] / known["train_seconds"]
    return {
        "train_seconds": seconds,
        "train_gpu_joules": counter_ratio(reference) * (low + high) / 2,
        "train_cpu_joules": cpu_watts * seconds,
        "estimated": True,
    }


def study_seconds(dataset: str, method_dir: str) -> float:
    found = design.PROJECTS.glob(f"{dataset}/*/{method_dir}/metrics.json")
    return float(np.median([json.loads(p.read_text())["train_seconds"] for p in found]))


def read_runs(energy_dir: pl.Path) -> dict:
    """Per dataset and method slug, the run_energy of each run, repeats
    included, or the estimate of a throttled Temporal-IDIR run."""
    found = {}
    for dataset in DATASETS:
        for root in [energy_dir, *sorted(energy_dir.glob("repeat-*"))]:
            for path in sorted((root / dataset).glob("*/*/metrics.json")):
                if method := METHODS.get(path.parent.name):
                    runs = found.setdefault(dataset, {}).setdefault(method, [])
                    runs.append(run_energy(json.loads(path.read_text())))
        throttled = energy_dir / "throttled" / f"{dataset}-temporal-gpu.csv"
        references = [
            p.parent
            for other in DATASETS
            if other != dataset
            for p in sorted((energy_dir / other).glob(f"*/{TEMPORAL}/metrics.json"))
        ]
        if throttled.exists() and references:
            watts = unthrottled_watts(samples(throttled))
            seconds = study_seconds(dataset, TEMPORAL)
            metrics = estimate(watts, seconds, references[0])
            found.setdefault(dataset, {})["temporal"] = [run_energy(metrics)]
    return found


def medians(runs: list[dict]) -> dict:
    return {key: float(np.median([run[key] for run in runs])) for key in runs[0]}


def values(found: dict) -> dict[str, str]:
    """\\val keys per dataset: each method's mean GPU power (W) and energy per
    study (Wh, GPU and CPU), and Temporal-IDIR's energy over ftIDIR's."""
    out = {}
    for dataset, by_method in found.items():
        typical = {m: medians(runs) for m, runs in by_method.items()}
        for method, m in typical.items():
            out[f"{dataset}/{method}/gpu-watts"] = f"{m['gpu'] / m['seconds']:.0f}"
            wh = paper_numbers.significant(m["total"] / 3600)
            out[f"{dataset}/{method}/energy"] = f"{wh}\\,Wh"
        ratio = typical["temporal"]["total"] / typical["ftidir"]["total"]
        out[f"{dataset}/energy-ratio"] = f"{ratio:.0f}"
    return out


def summary(found: dict) -> str:
    lines = ["dataset method runs seconds gpu_W gpu_Wh total_Wh"]
    for dataset, by_method in found.items():
        for method, runs in by_method.items():
            m = medians(runs)
            mark = "*" if m["estimated"] else ""
            lines.append(
                f"{dataset} {method}{mark} {len(runs)} {m['seconds']:.0f} "
                f"{m['gpu'] / m['seconds']:.0f} {m['gpu'] / 3600:.2f} "
                f"{m['total'] / 3600:.2f}"
            )
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    found = read_runs(pl.Path(argv[0]).expanduser())
    print(summary(found))
    if len(argv) > 1:
        text = paper_numbers.definitions(values(found), [], "numbers/energy.py")
        (pl.Path(argv[1]) / "energy.tex").write_text(text)


if __name__ == "__main__":
    main()
