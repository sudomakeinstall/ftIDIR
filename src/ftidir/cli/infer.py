# System
import argparse
import json
import pathlib as pl

# Internal
from ftidir import config, energy, inference, model
from ftidir.cli import common, register


def run(cfg: config.PairExperiment, trained_dir: pl.Path, run_dir: pl.Path) -> dict:
    """Outputs of the networks trained in trained_dir, or in the run it took
    them from (e.g. the sequence run of a pair_* run), without training."""
    trained_metrics = json.loads((trained_dir / "metrics.json").read_text())
    networks_dir = pl.Path(trained_metrics.get("networks_from", trained_dir))
    source, target, masks = register.read_pair(cfg.io)
    device = model.resolve_device(cfg.registration.train.device)
    networks = inference.pair_networks(cfg, networks_dir, device)
    metrics = common.loss_metrics(model.read_losses(networks_dir))
    for key in energy.KEYS:
        if key in trained_metrics:
            metrics[key] = trained_metrics[key]
    metrics["networks_from"] = str(networks_dir)
    return register.write_outputs(
        cfg, networks, source, target, masks, run_dir, metrics
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ftidir-infer",
        description="Rerun inference on the networks of a ftidir-register run.",
        epilog="Inference and io fields can be overridden with dotted flags, "
        "e.g. --inference.mode forward. The run is written to "
        "<io.out_dir>/<io.run_name>, <run_dir name>_infer by default.",
    )
    parser.add_argument(
        "run_dir", type=pl.Path, help="run directory of ftidir-register"
    )
    args, overrides = parser.parse_known_args(argv)
    trained_dir = args.run_dir.expanduser()
    resolved = trained_dir / "config.resolved.toml"
    trained = config.load_config(config.PairExperiment, resolved)
    cfg = config.load_config(config.PairExperiment, resolved, overrides)
    if cfg.registration != trained.registration:
        parser.error("registration settings are fixed by the trained networks")
    if cfg.io.run_name == trained.io.run_name:
        run_name = f"{trained_dir.name}_infer"
        cfg = cfg.model_copy(
            update={"io": cfg.io.model_copy(update={"run_name": run_name})}
        )
    run_dir = common.make_run_dir(cfg.io.out_dir, cfg.io.run_name)
    config.save_config(cfg, run_dir / "config.resolved.toml")
    metrics = run(cfg, trained_dir, run_dir)
    common.write_metrics(metrics, run_dir)
    print(f"Results written to {run_dir}")


if __name__ == "__main__":
    main()
