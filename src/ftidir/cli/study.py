# System
import argparse
import pathlib as pl

# Internal
from ftidir import config, io
from ftidir.cli import common, register, sequence


def eval_pairs(subject: config.StudySubject, img: pl.Path) -> list[tuple[int, int]]:
    pairs = config.reference_pairs(subject.reference_frames, io.frame_count(img))
    if subject.paired_frames is None:
        return pairs
    kept = set(subject.reference_frames) | set(subject.paired_frames)
    return [pair for pair in pairs if set(pair) <= kept]


def method_experiments(
    study: config.StudyConfig,
    subject: config.StudySubject,
    method: config.StudyMethod,
) -> list[config.ExperimentSettings]:
    """The runs of one method on one subject: a sequence experiment, or a pair
    experiment for each evaluated pair, and each consecutive pair if the
    subject is tracked."""
    img = study.subject_io(subject, method, []).img
    seq_io = study.subject_io(subject, method, eval_pairs(subject, img))
    overrides = (
        study.overrides
        + subject.overrides
        + method.overrides
        + subject.method_overrides.get(method.name, [])
    )
    if method.kind == "sequence":
        base = config.load_config(
            config.SequenceExperiment,
            method.config,
            overrides,
            defaults={"io": seq_io.model_dump()},
        )
        return [
            sequence.with_frame_count(
                config.SequenceExperiment.model_validate(
                    base.model_dump() | {"io": seq_io.model_dump()}
                )
            )
        ]
    base = config.load_config(config.PairExperiment, method.config, overrides)
    method_dir = seq_io.out_dir / seq_io.run_name
    pairs = seq_io.eval_pairs
    if subject.tracking:
        pairs = config.with_extra_pairs(
            pairs, config.consecutive_pairs(io.frame_count(img))
        )
    return [
        config.PairExperiment.model_validate(
            base.model_dump()
            | {"io": seq_io.pair_io(source, target, method_dir).model_dump()}
        )
        for source, target in pairs
    ]


def is_done(run_dir: pl.Path) -> bool:
    """Finished runs are skipped; an unfinished one must be removed by hand."""
    if (run_dir / "metrics.json").exists():
        return True
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} is incomplete; remove it to rerun")
    return False


def run_study(
    study: config.StudyConfig,
    subjects: list[str] | None = None,
    methods: list[str] | None = None,
):
    for subject, method in study.selected(subjects, methods):
        run = sequence.run if method.kind == "sequence" else register.run
        for cfg in method_experiments(study, subject, method):
            run_dir = cfg.io.out_dir.expanduser() / cfg.io.run_name
            if is_done(run_dir):
                print(f"Skipping finished run {run_dir}")
                continue
            common.run_experiment(cfg, run, cfg.io.out_dir, cfg.io.run_name)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ftidir-study",
        description="Run every method of a study manifest on every subject, "
        "skipping finished runs.",
    )
    parser.add_argument("manifest", type=pl.Path, help="study TOML file")
    parser.add_argument("--subjects", nargs="+", help="only these subjects")
    parser.add_argument("--methods", nargs="+", help="only these methods")
    args = parser.parse_args(argv)
    run_study(config.load_study(args.manifest), args.subjects, args.methods)


if __name__ == "__main__":
    main()
