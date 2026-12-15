"""The DIR-Lab tuning search's stages, as decided by
experiments/search/tuning.py (<dirlab_dir>/tuning.json), and the rule's scores,
for experiments/search/tuning.py and experiments/figures/tuning.py: stage A's
cycle loss weight and schedule at the greedy selection's setting, stage B1's
learning rate and steps at each cell tied with stage A's pick, stage B2's
network and SIREN omega at stage B1's pick, seed 42, and stage C's seeds 42-44
of the pick and the runner-up. A cell is scored by its change in the greedy
criterion (the mean change over the four landmark sets of
experiments/common/design.py) and in T00 -> T50 from the selection's three
seeds, its folded voxels and its training time relative to the selection's; it
is feasible if fold-free and non-inferior.
"""

# System
import json
import pathlib as pl
import re

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.feature_bars as feature_bars

CASES = [f"case{i}" for i in range(1, 11)]
FOLDED_MEAN = 1e-3
FOLDED_CASE = 1e-2
NON_INFERIOR = 0.05
# Stage A's cells: two labels and the run suffix of each; later stages' cells
# may name a tuple of suffixes, whose runs are averaged
CYCLE = [
    ("$10^{-3}$", "Constant", "cycle_1e-3"),
    ("$10^{-2}$", "Constant", "cycle_1e-2"),
    ("$10^{-2}$", "Ramped", "cycle_1e-2_ramp"),
    ("$3 \\cdot 10^{-2}$", "Constant", "cycle_3e-2"),
    ("$3 \\cdot 10^{-2}$", "Ramped", "cycle_3e-2_ramp"),
    ("$10^{-1}$", "Constant", "cycle_1e-1_constant"),
    ("$10^{-1}$", "Ramped", "cycle_1e-1"),
    ("$3 \\cdot 10^{-1}$", "Ramped", "cycle_3e-1_ramp"),
    ("$1$", "Ramped", "cycle_1_ramp"),
]
STEP_GRID = [(lr, steps) for lr in [3, 5] for steps in [5, 3, 2]]
NETWORK_GRID = [
    (3, 256, 16),
    (3, 256, 64),
    (3, 128, 32),
    (3, 128, 64),
    (3, 128, 128),
    (2, 256, 32),
    (2, 256, 64),
]
SEEDS = [42, 43, 44]


def power_label(text: str) -> str:
    """LaTeX of a number written as 3e-4 or 1e-4."""
    mantissa, exponent = text.split("e")
    power = f"10^{{{int(exponent)}}}"
    return f"${power}$" if mantissa == "1" else f"${mantissa} \\cdot {power}$"


def learning_rate(run: str) -> str:
    """LaTeX learning rate of a run suffix, the default 1e-4 if it sets none."""
    found = re.search(r"_lr(\d+e-\d+)", run)
    return power_label(found[1] if found else "1e-4")


def cycle_label(run: str) -> str:
    """Stage A's weight and schedule of a cell."""
    return next(
        f"{schedule} {weight}" for weight, schedule, name in CYCLE if name == run
    )


def steps_cells(starts: list[str]) -> list[tuple[str, str, str]]:
    """Stage B1's cells: for each start, its 10,000 steps, then the grid."""
    cells = []
    for start in starts:
        cycle = cycle_label(start)
        cells += [(f"{cycle}, {power_label('1e-4')}", "10", start)] + [
            (
                f"{cycle}, {power_label(f'{lr}e-4')}",
                f"{steps}",
                f"{start}_lr{lr}e-4_steps{steps}k",
            )
            for lr, steps in STEP_GRID
        ]
    return cells


def network_cells(start: str) -> list[tuple[str, str, str]]:
    """Stage B2's cells: the start's 3 x 256 at omega 32, then the grid."""
    return [("$3 \\times 256$", "32", start)] + [
        (
            f"${depth} \\times {width}$",
            f"{omega}",
            f"{start}_{depth}x{width}_omega{omega}",
        )
        for depth, width, omega in NETWORK_GRID
    ]


def seeds_cells(finalists: list[str]) -> list[tuple[str, str, str | tuple[str, ...]]]:
    """Stage C's cells: each finalist's seeds, then their mean."""
    cells = []
    for run in finalists:
        label = learning_rate(run)
        seeds = [
            (label, f"{seed}", f"{run}_seed{seed}" if seed > 42 else run)
            for seed in SEEDS
        ]
        cells += seeds + [(label, "Mean", tuple(name for *_, name in seeds))]
    return cells


def stages(decisions: list[dict]) -> list[tuple]:
    """Name, row label form, cells and the cells carried to the next stage of
    each stage, from the decisions of experiments/search/tuning.py:
    stage A's tied cells, and each later stage's pick."""
    by_stage = {d["stage"]: d for d in decisions}
    cycle, steps, network = (by_stage[s]["pick"] for s in ["A", "B1", "B2"])
    tied = by_stage["A"].get("tied", [cycle])
    final, second = by_stage["C"]["pick"], by_stage["C"]["runner_up"]
    seeds = seeds_cells([network] + ([second] if second else []))
    final_mean = next(
        run for *_, run in seeds if isinstance(run, tuple) and run[0] == final
    )
    return [
        ("cycle", "{}, {}", CYCLE, tied),
        ("steps", "{}, {}k Steps", steps_cells(tied), [steps]),
        ("network", "{}, $\\omega = {}$", network_cells(steps), [network]),
        ("seeds", "{}, {}", seeds, [final_mean]),
    ]


def read_decisions(dirlab_dir: pl.Path) -> list[dict]:
    return json.loads((dirlab_dir / "tuning.json").read_text())


def run_table(dirlab_dir: pl.Path, run: str) -> np.ndarray | None:
    """Each landmark set's error, training time and folded percentage (rows)
    for each case (columns), None if a case is unfinished."""
    rows = [dirlab_runs.run_values(dirlab_dir / case, run) for case in CASES]
    keys = design.KEYS + ["seconds", "folded"]
    if any(row is None or any(key not in row for key in keys) for row in rows):
        return None
    return np.array([[row[key] for row in rows] for key in keys])


def score(values: np.ndarray, selected: np.ndarray) -> dict:
    criterion = (values[:-2] - selected[:-2]).mean(0)
    folded = values[-1]
    return {
        "criterion": criterion.mean(),
        "interval": feature_bars.interval(criterion),
        "extreme": (values[0] - selected[0]).mean(),
        "folded": folded.mean(),
        "folded_case": folded.max(),
        "time": values[-2].mean() / selected[-2].mean(),
    }


def feasible(found: dict) -> bool:
    fold_free = found["folded"] < FOLDED_MEAN and found["folded_case"] < FOLDED_CASE
    return fold_free and max(found["criterion"], found["extreme"]) <= NON_INFERIOR
