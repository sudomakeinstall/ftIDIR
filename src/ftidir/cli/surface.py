# System
import argparse
import json
import pathlib as pl

# Third Party
import torch as t

# Internal
from ftidir import config, consistency, io, labels, model
from ftidir.cli import common
from ftidir.cli import consistency as consistency_cli
from ftidir.cli import study as study_cli


def pair_surface_metrics(
    source: io.Image,
    target: io.Image,
    target_to_source: io.Image,
    source_to_target: io.Image,
    names: dict[int, str],
) -> dict:
    """Surface distances of the source labels warped onto the target
    (target_to_source) and of the target labels warped onto the source
    (source_to_target), as {hd95,assd}_<direction>; structures missing from
    either map are None."""
    io.require_same_grid(target_to_source=target_to_source, labels_target=target)
    io.require_same_grid(source_to_target=source_to_target, labels_source=source)
    metrics = {}
    for direction, warped, reference in [
        ("target_to_source", target_to_source, target),
        ("source_to_target", source_to_target, source),
    ]:
        scores = labels.surface_metrics(
            warped.array, reference.array, reference.voxel_size_zyx, names
        )
        for key, values in scores.items():
            metrics[f"{key}_{direction}"] = common.none_for_nan(values)
    return metrics


def run_surface(
    study: config.StudyConfig,
    subjects: list[str] | None = None,
    methods: list[str] | None = None,
):
    """Write surface.json into each evaluated pair of each method run that has
    warped labels, skipping pairs that have one."""
    for subject, method in study.selected(subjects, methods):
        seq_io = study.subject_io(subject, method, [])
        method_dir = seq_io.out_dir.expanduser() / method.name
        for source, target in study_cli.eval_pairs(subject, seq_io.img):
            pair_dir = method_dir / f"pair_{source}_{target}"
            out_path = pair_dir / "surface.json"
            warped = [
                pair_dir / f"warped_labels_{direction}.nii.gz"
                for direction in ["target_to_source", "source_to_target"]
            ]
            if out_path.exists() or not all(p.exists() for p in warped):
                continue
            label_maps = [
                labels.read_labels(config.frame_path(seq_io.labels, frame))
                for frame in [source, target]
            ]
            names = labels.names_or_numbered(
                config.evaluated_names(seq_io), *(m.array for m in label_maps)
            )
            metrics = pair_surface_metrics(
                *label_maps, *(labels.read_labels(p) for p in warped), names
            )
            out_path.write_text(json.dumps(metrics, indent=2))
        print(f"Surface distances done for {subject.name}/{method.name}")


def tracked_surface_metrics(
    displacement, label_maps: dict[int, io.Image], frame_count: int, names, device
) -> dict:
    """Surface distances of each reference frame's labels carried to each other
    reference frame of label_maps by each route of consistency.label_routes,
    by "<start>_<end>" then route."""
    found = {}
    for start, start_labels in label_maps.items():
        carried_from = t.as_tensor(start_labels.array).to(device)
        for end, end_labels in label_maps.items():
            if start == end:
                continue
            carried = consistency.carried_labels(
                displacement, carried_from, start, end, frame_count
            )
            found[f"{start}_{end}"] = {
                route: {
                    key: common.none_for_nan(scores)
                    for key, scores in labels.surface_metrics(
                        warped, end_labels.array, end_labels.voxel_size_zyx, names
                    ).items()
                }
                for route, warped in carried.items()
            }
    return found


def run_tracked_surface(
    study: config.StudyConfig,
    subjects: list[str] | None = None,
    methods: list[str] | None = None,
    taylor: bool = False,
):
    """Write label_tracking_surface.json (tracked_surface_metrics) into each
    finished method run that tracks labels (as ftidir-consistency decides for
    label_tracking.json), skipping runs that have one; with taylor,
    label_tracking_surface_taylor.json from each method's Taylor inference,
    for the methods that infer so."""
    device = model.resolve_device("auto")
    for subject, method in study.selected(subjects, methods):
        run = consistency_cli.method_run(
            study, subject, method, device=device, taylor=taylor
        )
        out_path = consistency_cli.output_path(
            run.method_dir, "label_tracking_surface", taylor
        )
        if out_path.exists() or not consistency_cli.tracks_labels(run):
            continue
        if not consistency_cli.is_finished(method, run.method_dir, run.pairs):
            continue
        if taylor and not consistency_cli.inference_order(run.method_dir):
            continue
        label_maps = {
            frame: labels.read_labels(config.frame_path(run.seq_io.labels, frame))
            for frame in subject.reference_frames
        }
        found = tracked_surface_metrics(
            run.displacement,
            label_maps,
            run.frame_count,
            labels.names_or_numbered(
                config.evaluated_names(run.seq_io),
                *(m.array for m in label_maps.values()),
            ),
            device,
        )
        out_path.write_text(json.dumps(found, indent=2))
        print(f"Tracked surface distances done for {subject.name}/{method.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ftidir-surface",
        description="Surface distances (HD95, ASSD) of the warped labels of each "
        "evaluated pair of a study.",
    )
    parser.add_argument("manifest", type=pl.Path, help="study TOML file")
    parser.add_argument("--subjects", nargs="+", help="only these subjects")
    parser.add_argument("--methods", nargs="+", help="only these methods")
    parser.add_argument(
        "--tracked",
        action="store_true",
        help="instead, the surface distances of the reference frames' labels "
        "carried to each other directly and through each consecutive frame",
    )
    parser.add_argument(
        "--taylor",
        action="store_true",
        help="with --tracked, from each method's Taylor inference, for the "
        "methods that infer so",
    )
    args = parser.parse_args(argv)
    study = config.load_study(args.manifest)
    if args.tracked:
        run_tracked_surface(study, args.subjects, args.methods, args.taylor)
    else:
        run_surface(study, args.subjects, args.methods)


if __name__ == "__main__":
    main()
