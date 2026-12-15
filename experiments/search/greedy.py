"""Greedy forward selection on DIR-Lab under the rules of the paper (Section
"Greedy forward selection"): each step trains every remaining candidate of
experiments/common/design.py, added to the features selected so far, with
seed 42, and scores it by its change in landmark error from the selection
(the mean of seeds 42-44), averaged over the four measures.
A candidate is eligible if it does not worsen T00 -> T50 and uses no
knowledge of which frames are evaluated (which excludes 6:1 frame weights).
The step selects the eligible candidate with the lowest score if its 95%
interval over cases excludes zero and it improves the score by at least
0.05 mm; otherwise the selection stops. Variants of one slot stay candidates
until one is selected. Each selection then trains seeds 43 and 44. Taylor
inference, which changes only inference, is not a candidate: it is tried on
the final tuned model (experiments/search/tuning.py).

The manifest (all runs so far) is rewritten before every batch of runs, which
go through experiments/timing/run_locked.sh, and every decision is appended to
<out_dir>/greedy.json. Stops with an error, for a person to look, if a run
fails or a case lacks a result.

Usage: uv run python -m experiments.search.greedy <manifest_out.toml>
       uv run python -m experiments.search.greedy --score <out_dir> (decisions
       of an existing run directory, without training)
"""

# System
import json
import pathlib as pl
import re
import subprocess
import sys

# Third Party
import numpy as np

# Internal
import experiments.common.design as design
import experiments.common.dirlab_runs as dirlab_runs
import experiments.common.feature_bars as feature_bars

TEMPLATE = pl.Path("configs/dirlab_greedy.toml")
OUT_DIR = f"{design.PROJECTS_TEXT}/dirlab"
# Taylor inference changes only inference, which tracking does not use, and
# interacts with the cycle loss that tuning adds, so it is tried on the final
# tuned model instead
LATER = ["taylor_1"]
CANDIDATES = [name for name in design.CANDIDATES if name not in LATER]
# Overrides of each candidate, added to configs/dirlab_ft_base.toml
FEATURES = {
    "schedule_cosine": ["--registration.optim.schedule", "cosine"],
    "schedule_step_750": ["--registration.optim.schedule", "step"],
    "position_frequencies_6_anneal_5e-1": [
        "--registration.network.position_frequencies", "6",
        "--registration.network.position_anneal", "0.5",
    ],
    "position_frequencies_6": ["--registration.network.position_frequencies", "6"],
    "skip_connection": ["--registration.network.skip_connection", "true"],
    "layers_5x512": [
        "--registration.network.layers", "[7, 512, 512, 512, 512, 512, 3]",
    ],
    "output_init_small": ["--registration.network.output_init", "small"],
    "frame_weights_6": [
        "--registration.train.frame_weights", "[6, 1, 1, 1, 1, 6, 1, 1, 1, 1]",
    ],
    "chain_1e-2": ["--registration.chain.alpha", "1e-2"],
    "distance_5e-2": [
        "--registration.distance.alpha", "5e-2",
        "--registration.distance.clip_mm", "50",
    ],
    "displacement_difference": ["--registration.network.displacement", "difference"],
    "cycle_1e-3": ["--registration.cycle.alpha", "1e-3"],
    "jacobian_targets": [
        "--registration.regularization.jacobian", "true",
        "--registration.regularization.jacobian_targets", "true",
    ],
    "jacobian": ["--registration.regularization.jacobian", "true"],
}  # fmt: skip
EXCLUDED = {"frame_weights_6"}
SLOTS = [
    {"schedule_cosine", "schedule_step_750"},
    {"position_frequencies_6", "position_frequencies_6_anneal_5e-1"},
    {"jacobian", "jacobian_targets"},
]
MINIMUM_MM = 0.05
SEEDS = design.SEEDS[1:]
HEADER = """\
# Greedy forward selection on DIR-Lab by experiments/search/greedy.py, under the
# paper's rules (Section "Greedy forward selection"). Generated; do not edit by hand.
# Run: uv run python -m experiments.search.greedy configs/dirlab_greedy.toml
"""


def remaining(selected: list[str]) -> list[str]:
    """Candidates not selected and not in the slot of a selected one."""
    taken = set(selected)
    for slot in SLOTS:
        if taken & slot:
            taken |= slot
    return [name for name in CANDIDATES if name not in taken]


def method_entry(name: str, overrides: list[str]) -> str:
    lines = [
        "[[methods]]",
        f'name = "{name}"',
        'kind = "sequence"',
        'config = "configs/dirlab_ft_base.toml"',
    ]
    if overrides:
        pairs = [overrides[i : i + 2] for i in range(0, len(overrides), 2)]
        lines += ["overrides = ["]
        lines += [f'  "{flag}", "{value}",' for flag, value in pairs]
        lines += ["]"]
    return "\n".join(lines)


def run_overrides(selected, candidate, seed, features) -> list[str]:
    found = [flag for name in selected for flag in features[name]]
    if candidate:
        found += features[candidate]
    if seed != 42:
        found += ["--registration.train.seed", str(seed)]
    return found


def manifest_text(
    template: str, runs: dict[str, list[str]], header: str = HEADER
) -> str:
    """The template's settings and subjects with out_dir set to OUT_DIR and the
    given runs (name -> overrides) as methods, under header."""
    settings = template[template.index("out_dir") : template.index("[[methods]]")]
    settings = re.sub(
        r'^out_dir = ".*"', f'out_dir = "{OUT_DIR}"', settings, count=1, flags=re.M
    )
    entries = [method_entry(name, overrides) for name, overrides in runs.items()]
    return header + "\n" + settings + "\n\n".join(entries) + "\n"


def case_criterion(values: dict, run: str, reference: list[str], cases) -> dict:
    """Per-case change from the reference's seed mean of each metric and their
    mean, the criterion."""
    changes = {}
    for key in design.KEYS:
        seeds = np.mean(
            [feature_bars.case_values(values, r, cases, key) for r in reference], 0
        )
        changes[key] = feature_bars.case_values(values, run, cases, key) - seeds
    changes["criterion"] = np.mean([changes[key] for key in design.KEYS], 0)
    return changes


def decide(values: dict, candidates: dict[str, str], reference, cases) -> dict:
    """Scores of each candidate (feature -> run) and the step's decision."""
    scores = {}
    for feature, run in candidates.items():
        changes = case_criterion(values, run, reference, cases)
        scores[feature] = {
            "run": run,
            "criterion": float(changes["criterion"].mean()),
            "interval": float(feature_bars.interval(changes["criterion"])),
            "extreme": float(changes["extreme"].mean()),
            "eligible": bool(
                changes["extreme"].mean() <= 0 and feature not in EXCLUDED
            ),
        }
    eligible = [f for f, s in scores.items() if s["eligible"]]
    best = min(eligible, key=lambda f: scores[f]["criterion"]) if eligible else None
    chosen = None
    if best is not None:
        s = scores[best]
        excludes_zero = s["criterion"] + s["interval"] < 0
        if excludes_zero and -s["criterion"] >= MINIMUM_MM:
            chosen = best
    return {"scores": scores, "best": best, "selected": chosen}


def read_values(
    out_dir: pl.Path, runs: list[str], strict: bool = True
) -> tuple[dict, list[str]]:
    """Values of every run by case, and the cases; stops if one is missing,
    or, unless strict, leaves that run out."""
    case_dirs = dirlab_runs.case_folders(out_dir)
    values = {
        (run, "pair_0_5"): {
            d.name: dirlab_runs.run_values(d, run, "pair_0_5") for d in case_dirs
        }
        for run in runs
    }
    for run, by_case in list(values.items()):
        for case, found in by_case.items():
            if found is None or any(key not in found for key in design.KEYS):
                if strict:
                    raise SystemExit(f"{run[0]}: {case} has no complete result")
                del values[run]
                break
    return values, [d.name for d in case_dirs]


def score_step(
    out_dir: pl.Path, selected: list[str], features: list[str], strict: bool = True
) -> dict:
    """The decision on the given candidate features added to the selection."""
    reference = design.seed_runs(selected)
    candidates = {f: f"{design.prefix(selected)}_{f}" for f in features}
    values, cases = read_values(out_dir, reference + list(candidates.values()), strict)
    candidates = {
        f: run for f, run in candidates.items() if (run, "pair_0_5") in values
    }
    return decide(
        values,
        {f: (run, "pair_0_5") for f, run in candidates.items()},
        [(run, "pair_0_5") for run in reference],
        cases,
    )


def train(manifest: pl.Path, runs: list[str]):
    subprocess.run(
        ["experiments/timing/run_locked.sh", str(manifest), *runs], check=True
    )


def run(manifest: pl.Path):
    """The whole selection from scratch: steps over the candidates until one
    selects nothing."""
    template = TEMPLATE.read_text()
    out_dir = pl.Path(OUT_DIR).expanduser()
    log = out_dir / "greedy.json"
    if log.exists():
        raise SystemExit(f"{log} exists; this runs the selection from scratch")
    decisions, selected, runs = [], [], {}

    def add(new: dict[str, list[str]]):
        runs.update(new)
        manifest.write_text(manifest_text(template, runs))
        train(manifest, list(new))

    def seeds():
        add(
            {
                name: run_overrides(selected, None, seed, FEATURES)
                for name, seed in zip(
                    design.seed_runs(selected), [42, *SEEDS], strict=True
                )
            }
        )

    def step(candidates: list[str]) -> str | None:
        add(
            {
                f"{design.prefix(selected)}_{f}": run_overrides(
                    selected, f, 42, FEATURES
                )
                for f in candidates
            }
        )
        decision = {"step": len(decisions) + 1, "candidates": candidates}
        decision |= score_step(out_dir, selected, candidates)
        decisions.append(decision)
        log.write_text(json.dumps(decisions, indent=2))
        print(
            f"step {decision['step']}: best {decision['best']}, "
            f"selected {decision['selected']}",
            flush=True,
        )
        return decision["selected"]

    seeds()
    while candidates := remaining(selected):
        chosen = step(candidates)
        if chosen is None:
            break
        selected.append(chosen)
        seeds()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "--score":
        out_dir, selected = pl.Path(argv[1]).expanduser(), []
        while True:
            decision = score_step(out_dir, selected, remaining(selected), strict=False)
            best = decision["scores"][decision["best"]]
            print(
                f"step {len(selected) + 1}: {len(decision['scores'])} candidates, "
                f"best {decision['best']} ({best['criterion']:+.3f} "
                f"+/- {best['interval']:.3f} mm), selected {decision['selected']}"
            )
            if decision["selected"] is None:
                break
            selected.append(decision["selected"])
        return
    run(pl.Path(argv[0]))


if __name__ == "__main__":
    main()
