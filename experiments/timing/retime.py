"""Measures the training time and energy of a study manifest's runs: trains
them again, without evaluating them, into a folder mirroring the study's (read
by experiments/numbers/energy.py). Checks before every run that the GPU
graphics clock is locked at LOCKED_MHZ (default 1200), as
experiments/timing/run_locked.sh does, and waits until the GPU is below
START_CELSIUS (default 80); a run throttled by heat
(experiments/timing/gpu_gate.py, samples in its gpu.csv) is run once more, and
marked THROTTLED in the output if it is again. Finished runs are skipped, and
the unfinished one of an interrupted call is removed and run again. With
--unlocked, the clock is not checked, the GPU is not left to cool, and a
throttled run is only marked, for timing at the stock clock.

Usage: uv run python -m experiments.timing.retime <manifest> <out_dir>
       [--methods ...] [--subjects ...] [--pairs N (of each pairwise run)]
       [--unlocked]
"""

# System
import argparse
import datetime
import pathlib as pl
import shutil

# Internal
import experiments.common.design as design
import experiments.timing.gpu_gate as gpu_gate
from ftidir import config
from ftidir.cli import common, register, sequence
from ftidir.cli import study as study_cli


def retimed_dir(run_dir: pl.Path, studies: pl.Path, out_dir: pl.Path) -> pl.Path:
    """The folder of out_dir at run_dir's place under studies."""
    return out_dir / run_dir.relative_to(studies)


def train_once(
    cfg, kind: str, run_dir: pl.Path, locked: bool = True
) -> tuple[dict, int]:
    """Trains into a new run_dir; the metrics and the throttled samples."""
    if locked:
        gpu_gate.wait_cool()
        gpu_gate.require_locked_clock()
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    common.save_config(cfg, run_dir)
    train = sequence.train if kind == "sequence" else register.train
    with gpu_gate.Sampler(run_dir / "gpu.csv") as sampler:
        *_, metrics = train(cfg, run_dir)
    if locked:
        gpu_gate.require_locked_clock()
    return metrics, sampler.throttled()


def retime(cfg, kind: str, run_dir: pl.Path, locked: bool = True):
    metrics, throttled = train_once(cfg, kind, run_dir, locked)
    if throttled and locked:
        print(f"{run_dir} throttled in {throttled} samples; again", flush=True)
        metrics, throttled = train_once(cfg, kind, run_dir)
    common.write_metrics(metrics, run_dir)
    mark = f" THROTTLED in {throttled} samples" if throttled else ""
    print(
        f"{datetime.datetime.now():%F %T} {run_dir} "
        f"{metrics['train_seconds']:.1f} s{mark}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="retime")
    parser.add_argument("manifest", type=pl.Path)
    parser.add_argument("out_dir", type=pl.Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--unlocked", action="store_true")
    args = parser.parse_args(argv)
    study = config.load_study(args.manifest)
    study.check_selection(args.subjects, args.methods)
    out_dir = args.out_dir.expanduser()
    for method in study.methods:
        if args.methods and method.name not in args.methods:
            continue
        for subject in study.subjects:
            if args.subjects and subject.name not in args.subjects:
                continue
            cfgs = study_cli.method_experiments(study, subject, method)
            for cfg in cfgs[: args.pairs]:
                run_dir = cfg.io.out_dir.expanduser() / cfg.io.run_name
                target = retimed_dir(run_dir, design.PROJECTS, out_dir)
                if (target / "metrics.json").exists():
                    continue
                retime(cfg, method.kind, target, not args.unlocked)


if __name__ == "__main__":
    main()
