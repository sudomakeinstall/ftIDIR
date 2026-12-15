# System
import argparse
import datetime
import json
import math
import pathlib as pl

# Internal
from ftidir import config, energy


def parse_experiment[T: config.ExperimentSettings](
    cls: type[T], argv: list[str] | None, prog: str
) -> T:
    parser = argparse.ArgumentParser(
        prog=prog,
        epilog="Any config field can be overridden with dotted flags, "
        "e.g. --registration.train.epochs 100",
    )
    parser.add_argument("config", type=pl.Path, help="experiment TOML file")
    args, overrides = parser.parse_known_args(argv)
    return config.load_config(cls, args.config, overrides)


def make_run_dir(out_dir: pl.Path, run_name: str | None = None) -> pl.Path:
    """Create out_dir/run_name, or out_dir/<timestamp> without a name; an
    existing run directory is never reused."""
    name = run_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir.expanduser() / name
    run_dir.mkdir(parents=True)
    return run_dir


def write_metrics(metrics: dict, run_dir: pl.Path):
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def run_experiment(cfg, run, out_dir: pl.Path, run_name: str | None) -> pl.Path:
    """Run cfg in a new run directory with its resolved config and metrics."""
    run_dir = make_run_dir(out_dir, run_name)
    save_config(cfg, run_dir)
    write_metrics(run(cfg, run_dir), run_dir)
    print(f"Results written to {run_dir}")
    return run_dir


def save_config(cfg, run_dir: pl.Path):
    config.save_config(cfg, run_dir / "config.resolved.toml")


def timed_fit(registrator) -> dict:
    """Train registrator; returns its training time and energy
    (energy.EnergyMeter)."""
    with energy.EnergyMeter() as meter:
        registrator.fit()
    return meter.metrics


def loss_metrics(curves: dict) -> dict:
    """The first and last total loss, and the last data and cycle losses, of
    loss curves by name (model.LOSS_CURVES)."""
    metrics = {
        "loss_initial": float(curves["loss"][0]),
        "loss_final": float(curves["loss"][-1]),
        "data_loss_final": float(curves["data_loss"][-1]),
    }
    if "cycle_loss" in curves:
        metrics["cycle_loss_final"] = float(curves["cycle_loss"][-1])
    return metrics


def none_for_nan(scores: dict[str, float]) -> dict[str, float | None]:
    """Scores with NaN (a structure missing from a label map) as None, for
    JSON."""
    return {name: None if math.isnan(v) else v for name, v in scores.items()}
