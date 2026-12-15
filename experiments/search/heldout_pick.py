"""Writes configs/ftidir.toml, the final pick of the DIR-Lab tuning: the greedy
selection with the stage C pick of experiments/search/tuning.py, and Taylor
inference at the order selected, if any. It is that run's config in the tuning
manifest with its overrides applied (seed 42, so it has no seed override) and
without io, which the held-out manifests and the command line supply.

Usage: uv run python -m experiments.search.heldout_pick <tuning_manifest> [out.toml]
"""

# System
import json
import pathlib as pl
import sys

# Third Party
import tomlkit as tk

# Internal
import experiments.common.design as design
import experiments.search.greedy as greedy_search
from ftidir import config

OUT = "configs/ftidir.toml"
HEADER = [
    "ftIDIR, the final pick of the DIR-Lab tuning, written by",
    "experiments/search/heldout_pick.py; give the data with --io.img.",
]


def final_run(greedy: list[dict], tuning: list[dict]) -> str:
    """Run name of the final pick in the tuning manifest."""
    selected = [d["selected"] for d in greedy if d["selected"]]
    final = next(d["pick"] for d in tuning if d["stage"] == "C")
    taylor = next(d["selected"] for d in tuning if d["stage"] == "Taylor")
    name = f"{design.prefix(selected)}_{final}"
    order = 1 if taylor is True else int(taylor)
    return f"{name}_taylor_{order}" if order else name


def pick_method(manifest: pl.Path, run: str) -> dict:
    methods = tk.parse(manifest.read_text()).unwrap()["methods"]
    return next(m for m in methods if m["name"] == run)


def override_keys(overrides: list[str]) -> list[list[str]]:
    """Each override flag's dotted path, e.g. --a.b 1 -> [a, b]."""
    return [flag.removeprefix("--").split(".") for flag in overrides[::2]]


def tuned_config(base: pl.Path, overrides: list[str]) -> str:
    """base without io, its comments dropped, with the overrides' values
    resolved by the config model (so typed as the fields are)."""
    resolved = config.load_config(
        config.SequenceExperiment, base, overrides
    ).model_dump(mode="json")
    data = tk.parse(base.read_text()).unwrap()
    data.pop("io", None)
    for keys in override_keys(overrides):
        value, table = resolved, data
        for key in keys:
            value = value[key]
        for key in keys[:-1]:
            table = table.setdefault(key, {})
        table[keys[-1]] = value
    doc = tk.document()
    for line in HEADER:
        doc.add(tk.comment(line))
    doc.add(tk.nl())
    doc.update(data)
    return tk.dumps(doc)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    manifest, out = pl.Path(argv[0]), pl.Path(argv[1] if len(argv) > 1 else OUT)
    out_dir = pl.Path(greedy_search.OUT_DIR).expanduser()
    run = final_run(
        json.loads((out_dir / "greedy.json").read_text()),
        json.loads((out_dir / "tuning.json").read_text()),
    )
    method = pick_method(manifest, run)
    overrides = method.get("overrides", [])
    print(f"{out} <- {run}: {' '.join(overrides)}")
    out.write_text(tuned_config(pl.Path(method["config"]), overrides))


if __name__ == "__main__":
    main()
