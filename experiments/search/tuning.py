"""Tuning on DIR-Lab after experiments/search/greedy.py, under an objective
rule (below), with every stage's full grid up front: 1. Feasible: fold-free
(mean folded voxels < 0.001% over cases, no case > 0.01%) and non-inferior (the
greedy criterion and T00 -> T50 each at most 0.05 mm worse than the selection,
the mean of its seeds 42-44). 2. Pick the fastest feasible cell (mean training
time over cases). Cells within 1% of the fastest are tied: of those, the
incoming pick is kept if it is one (B2 and C); otherwise the one with the
fewest settings changed from the base is picked, then the learning rate closest
to the base's, the lowest cycle weight, the least folding and the best
criterion. 3. Replace it with another feasible cell only if that one is better
on the criterion by at least 0.05 mm with a 95% interval over cases excluding
zero, and at most 1.5x slower; repeat. Stages: A, cycle loss weight x schedule;
B1, learning rate x steps, from every cell tied with A's pick (and not beaten
by it as in 3); B2, network x SIREN omega, from B1's pick. Stage C trains seeds
43 and 44 of the final pick and of a runner-up (the best feasible cell of any
stage within 1.5x of the pick's time, if any) and applies the rule to their
3-seed means. Last, Taylor inference is tried on the final pick, first- and
second-order: its seeds 42-44 are trained again with each (the training is the
same) and evaluated with that inference (ftidir-consistency --taylor), and an
order is kept if, against the pick's 3-seed mean, it does not worsen T00 ->
T50, improves the criterion by at least 0.05 mm with a 95% interval over cases
excluding zero, and stays fold-free; if both are, the better on the criterion.
Stops with an error, for a person to look, if a stage has no feasible cell or
the greedy selection's network is not 3 x 256 at omega 32 (the grids assume
it).

Decisions are appended to <out_dir>/tuning.json.

Usage: uv run python -m experiments.search.tuning <manifest_out.toml>
       uv run python -m experiments.search.tuning --score <out_dir> (decisions
       of an existing run directory, without training)
"""

# System
import json
import pathlib as pl
import subprocess
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.feature_bars as feature_bars
import experiments.search.greedy as greedy_search
import experiments.search.tuning_stages as tuning_stages

MAXIMUM_SLOWDOWN = 1.5
TIE = 1.01
BASE_NETWORK = (3, 256, 32)
BETTER_MM = 0.05
HEADER = """\
# Tuning on DIR-Lab by experiments/search/tuning.py, under its objective rule,
# with every stage's grid up front.
# Generated; do not edit by hand.
# Run: uv run python -m experiments.search.tuning configs/dirlab_tuning.toml
"""
# Each stage's cells (run suffix -> settings), from the grids of
# experiments/search/tuning_stages.py: the cycle weight (from the suffix) and whether
# it ramps, the learning rate and steps, and the network and omega
CYCLE = {
    name: [name.split("_")[1], schedule == "Ramped"]
    for _, schedule, name in tuning_stages.CYCLE
}
STEPS = {
    f"lr{lr}e-4_steps{steps}k": [f"{lr}e-4", f"{steps}000"]
    for lr, steps in tuning_stages.STEP_GRID
}
NETWORK = {
    f"{depth}x{width}_omega{omega}": [depth, width, omega]
    for depth, width, omega in tuning_stages.NETWORK_GRID
}
SEEDS = [43, 44]
TAYLOR_ORDERS = [1, 2]


def taylor_overrides(order: int) -> list[str]:
    return ["--inference.mode", "cycle", "--inference.taylor_order", str(order)]


def cycle_overrides(alpha: str, ramp: bool) -> list[str]:
    found = ["--registration.cycle.alpha", alpha]
    return found + (["--registration.cycle.alpha_ramp", "true"] if ramp else [])


def steps_overrides(lr: str, epochs: str) -> list[str]:
    return ["--registration.optim.lr", lr, "--registration.train.epochs", epochs]


def network_overrides(depth: int, width: int, omega: int) -> list[str]:
    layers = ", ".join(str(n) for n in [7] + [width] * depth + [3])
    return [
        "--registration.network.layers",
        f"[{layers}]",
        "--registration.network.omega",
        str(omega),
    ]


def stage_cells(stage: str, start: str) -> dict[str, list[str]]:
    """Run suffix (after the selection's prefix) -> overrides added to the
    selection's, of each new cell of a stage starting from the run suffix
    start with its overrides."""
    if stage == "A":
        return {name: cycle_overrides(*cell) for name, cell in CYCLE.items()}
    if stage == "B1":
        return {
            f"{start}_{name}": steps_overrides(*cell) for name, cell in STEPS.items()
        }
    return {
        f"{start}_{name}": network_overrides(*cell) for name, cell in NETWORK.items()
    }


def part(suffix: str, names) -> str | None:
    """The longest of names that suffix starts with, as whole parts."""
    found = [n for n in names if suffix == n or suffix.startswith(f"{n}_")]
    return max(found, key=len, default=None)


def change(suffix: str) -> tuple[int, float, float]:
    """How far a run's settings are from the base's, to order ties: the number
    of settings changed, the learning rate and the cycle weight. Every rate tried
    is above the base's."""
    cycle = part(suffix, CYCLE)
    if cycle is None:
        raise ValueError(f"no cycle setting in {suffix!r}")
    alpha, ramp = CYCLE[cycle]
    changed, lr = 1 + ramp, 0.0
    rest = suffix.removeprefix(cycle).removeprefix("_")
    steps = part(rest, STEPS)
    if steps:
        changed, lr = changed + 2, float(STEPS[steps][0])
        rest = rest.removeprefix(steps).removeprefix("_")
    network = part(rest, NETWORK)
    if network:
        depth, width, omega = NETWORK[network]
        changed += (depth, width) != BASE_NETWORK[:2]
        changed += omega != BASE_NETWORK[2]
    return changed, lr, float(alpha)


def better(found: np.ndarray, current: np.ndarray, selected: np.ndarray) -> bool:
    """Whether found beats current on the criterion by the greedy rule."""
    differences = (found[:-2] - selected[:-2]).mean(0) - (
        current[:-2] - selected[:-2]
    ).mean(0)
    return (
        differences.mean() <= -BETTER_MM
        and differences.mean() + feature_bars.interval(differences) < 0
    )


def pick(
    cells: dict[str, np.ndarray], selected: np.ndarray, incoming: str | None = None
) -> tuple[str, dict]:
    """The rule's pick among cells (name -> table) and every cell's score."""
    scores = {
        name: tuning_stages.score(values, selected) for name, values in cells.items()
    }
    feasible = [name for name in cells if tuning_stages.feasible(scores[name])]
    if not feasible:
        raise SystemExit(f"no feasible cell among {list(cells)}")
    seconds = {name: cells[name][-2].mean() for name in feasible}
    fastest = min(seconds.values())
    chosen = min(
        (name for name in feasible if seconds[name] <= TIE * fastest),
        key=lambda n: (
            n != incoming,
            *change(n),
            scores[n]["folded"],
            scores[n]["criterion"],
        ),
    )
    while True:
        challengers = [
            name
            for name in feasible
            if seconds[name] <= MAXIMUM_SLOWDOWN * seconds[chosen]
            and better(cells[name], cells[chosen], selected)
        ]
        if not challengers:
            break
        chosen = min(challengers, key=lambda n: scores[n]["criterion"])
    return chosen, {
        name: {k: float(v) for k, v in s.items()} | {"feasible": name in feasible}
        for name, s in scores.items()
    }


def tied(
    cells: dict[str, np.ndarray], selected: np.ndarray, chosen: str, scored: dict
) -> list[str]:
    """The pick and the feasible cells tied with it in time and not beaten by
    it on the criterion."""
    seconds = {name: values[-2].mean() for name, values in cells.items()}
    return [
        name
        for name in cells
        if scored[name]["feasible"]
        and max(seconds[name], seconds[chosen])
        <= TIE * min(seconds[name], seconds[chosen])
        and not better(cells[chosen], cells[name], selected)
    ]


def runner_up(scored: dict, times: dict, chosen: str) -> str | None:
    """The best feasible cell other than the pick within 1.5x its time."""
    found = [
        name
        for name, s in scored.items()
        if s["feasible"]
        and name != chosen
        and times[name] <= MAXIMUM_SLOWDOWN * times[chosen]
    ]
    return min(found, key=lambda n: scored[n]["criterion"]) if found else None


class Tuning:
    """Runs and scores of the search from one greedy selection."""

    def __init__(self, out_dir: pl.Path, selected: list[str]):
        self.out_dir = out_dir
        self.selected = selected
        self.prefix = design.prefix(selected)
        seeds = [
            tuning_stages.run_table(out_dir, run) for run in design.seed_runs(selected)
        ]
        if any(seed is None for seed in seeds):
            raise SystemExit("the greedy selection's seed runs are unfinished")
        self.reference = np.mean(seeds, 0)

    def run_name(self, suffix: str, seed: int = 42) -> str:
        name = f"{self.prefix}_{suffix}" if suffix else self.prefix
        return name if seed == 42 else f"{name}_seed{seed}"


def score(out_dir: pl.Path, selected: list[str]) -> list[dict]:
    """Every stage's decision from finished runs."""
    tuning = Tuning(out_dir, selected)
    decisions = score_partial(out_dir, selected, 3)
    start = decisions[-1]["pick"]
    second = decisions[-1].pop("runner_up_candidate")
    finalists = [start] + ([second] if second else [])
    means = {}
    for suffix in finalists:
        runs = [tuning.run_name(suffix)] + [tuning.run_name(suffix, s) for s in SEEDS]
        values = [tuning_stages.run_table(out_dir, run) for run in runs]
        if any(v is None for v in values):
            raise SystemExit(f"stage C: {runs} unfinished")
        means[suffix] = np.mean(values, 0)
    final, found = pick(means, tuning.reference, start)
    decisions.append(
        {"stage": "C", "pick": final, "runner_up": second, "scores": found}
    )
    return decisions


def run(manifest: pl.Path):
    out_dir = pl.Path(greedy_search.OUT_DIR).expanduser()
    greedy = json.loads((out_dir / "greedy.json").read_text())
    selected = [d["selected"] for d in greedy if d["selected"]]
    base = [flag for name in selected for flag in greedy_search.FEATURES[name]]
    if any(name.startswith("layers_") for name in selected):
        raise SystemExit("the selection changed the network; the grids assume 3 x 256")
    tuning = Tuning(out_dir, selected)
    template = greedy_search.TEMPLATE.read_text()
    runs, overrides_of = {}, {"": []}
    log = out_dir / "tuning.json"
    decisions = []

    def train(new: dict[str, list[str]]):
        runs.update(new)
        manifest.write_text(greedy_search.manifest_text(template, runs, HEADER))
        greedy_search.train(manifest, list(new))

    start, starts = "", [""]
    for stage in ["A", "B1", "B2"]:
        cells = {
            suffix: overrides_of[origin] + extra
            for origin in starts
            for suffix, extra in stage_cells(stage, origin).items()
        }
        overrides_of |= cells
        train({tuning.run_name(s): base + overrides_of[s] for s in cells})
        decisions = score_partial(out_dir, selected, len(decisions) + 1)
        log.write_text(json.dumps(decisions, indent=2, default=float))
        start = decisions[-1]["pick"]
        starts = decisions[-1].get("tied", [start])
        print(f"stage {stage}: pick {start}")
    second = decisions[-1].get("runner_up_candidate")
    finalists = [start] + ([second] if second else [])
    train(
        {
            tuning.run_name(s, seed): base
            + overrides_of[s]
            + ["--registration.train.seed", str(seed)]
            for s in finalists
            for seed in SEEDS
        }
    )
    decisions = score(out_dir, selected)
    log.write_text(json.dumps(decisions, indent=2, default=float))
    final = decisions[-1]["pick"]
    print(f"stage C: pick {final}")
    taylor_runs = {
        tuning.run_name(f"{final}_taylor_{order}", seed): base
        + overrides_of[final]
        + taylor_overrides(order)
        + ([] if seed == 42 else ["--registration.train.seed", str(seed)])
        for order in TAYLOR_ORDERS
        for seed in [42, *SEEDS]
    }
    train(taylor_runs)
    subprocess.run(
        ["uv", "run", "ftidir-consistency", str(manifest), "--taylor", "--methods"]
        + list(taylor_runs),
        check=True,
    )
    decisions.append(taylor_decision(out_dir, selected, final))
    log.write_text(json.dumps(decisions, indent=2, default=float))
    print(f"Taylor: selected {decisions[-1]['selected']}")


def taylor_order_decision(
    tuning: Tuning, pick_values: np.ndarray, taylor_values: np.ndarray
) -> dict:
    """Whether Taylor inference at one order improves the final pick, by
    3-seed means."""
    found = tuning_stages.score(taylor_values, tuning.reference)
    differences = (taylor_values[:-2] - pick_values[:-2]).mean(0)
    extreme = (taylor_values[0] - pick_values[0]).mean()
    improves = better(taylor_values, pick_values, tuning.reference)
    fold_free = (
        found["folded"] < tuning_stages.FOLDED_MEAN
        and found["folded_case"] < tuning_stages.FOLDED_CASE
    )
    return {
        "criterion_change": float(differences.mean()),
        "interval": float(feature_bars.interval(differences)),
        "extreme_change": float(extreme),
        "fold_free": bool(fold_free),
        "improves": bool(extreme <= 0 and improves and fold_free),
    }


def taylor_decision(out_dir: pl.Path, selected: list[str], final: str) -> dict:
    """The Taylor order kept for the final pick (selected, 0 if none), by
    3-seed means, and each order's decision."""
    tuning = Tuning(out_dir, selected)
    means = {}
    for suffix in [final, *(f"{final}_taylor_{o}" for o in TAYLOR_ORDERS)]:
        runs = [tuning.run_name(suffix)] + [tuning.run_name(suffix, s) for s in SEEDS]
        values = [tuning_stages.run_table(out_dir, run) for run in runs]
        if any(v is None for v in values):
            raise SystemExit(f"Taylor: {runs} unfinished")
        means[suffix] = np.mean(values, 0)
    orders = {
        order: taylor_order_decision(
            tuning, means[final], means[f"{final}_taylor_{order}"]
        )
        for order in TAYLOR_ORDERS
    }
    kept = [order for order, found in orders.items() if found["improves"]]
    return {
        "stage": "Taylor",
        "orders": orders,
        "selected": min(kept, key=lambda o: orders[o]["criterion_change"])
        if kept
        else 0,
    }


def score_partial(out_dir: pl.Path, selected: list[str], stages: int) -> list[dict]:
    """The decisions of the first stages (1-3) from finished runs, the last
    with the runner-up it would bring to stage C."""
    tuning = Tuning(out_dir, selected)
    decisions, starts, scored, times = [], [""], {}, {}
    for stage in ["A", "B1", "B2"][:stages]:
        suffixes = [s for start in starts for s in stage_cells(stage, start)]
        suffixes += [start for start in starts if start]
        cells = {
            s: tuning_stages.run_table(out_dir, tuning.run_name(s)) for s in suffixes
        }
        missing = [s for s, v in cells.items() if v is None]
        if missing:
            raise SystemExit(f"stage {stage}: {missing} unfinished")
        incoming = starts[0] if stage == "B2" else None
        start, found = pick(cells, tuning.reference, incoming)
        scored |= found
        times |= {s: v[-2].mean() for s, v in cells.items()}
        starts = [start]
        decisions.append({"stage": stage, "pick": start, "scores": found})
        if stage == "A":
            starts = tied(cells, tuning.reference, start, found)
            decisions[-1]["tied"] = starts
    decisions[-1]["runner_up_candidate"] = runner_up(scored, times, start)
    return decisions


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--score"] and len(argv) > 1:
        out_dir = pl.Path(argv[1]).expanduser()
        selected = argv[2:] or design.SELECTED
        for decision in score(out_dir, selected):
            feasible = [n for n, s in decision["scores"].items() if s["feasible"]]
            print(
                f"stage {decision['stage']}: pick {decision['pick']}, "
                f"feasible {feasible}"
                + (
                    f", runner-up {decision['runner_up']}"
                    if "runner_up" in decision
                    else ""
                )
            )
        return
    if len(argv) != 1 or argv[0].startswith("-"):
        raise SystemExit(__doc__)
    run(pl.Path(argv[0]))


if __name__ == "__main__":
    main()
