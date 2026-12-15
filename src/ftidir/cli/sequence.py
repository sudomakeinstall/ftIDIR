# System
import pathlib as pl

# Internal
from ftidir import config, inference, io, labels, model, sequence
from ftidir.cli import common, register


def with_frame_count(cfg: config.SequenceExperiment) -> config.SequenceExperiment:
    """cfg with what follows from the 4D image's frame count: the time
    encoding's period, which the saved config carries to the pairs' inference,
    and, if unset, the evaluated pairs, frame 0 with every other frame."""
    if cfg.registration.network.time_period is not None:
        raise ValueError(
            "registration.network.time_period is the 4D image's frame count, "
            "set from the image; remove it from the config and overrides"
        )
    data = cfg.model_dump()
    count = io.frame_count(cfg.io.img)
    data["registration"]["network"]["time_period"] = float(count)
    if cfg.io.eval_pairs is None:
        data["io"]["eval_pairs"] = config.reference_pairs([0], count)
    return config.SequenceExperiment.model_validate(data)


def read_frame_images(template: pl.Path | None, numbers: list[int], read):
    if template is None:
        return None
    return [read(config.frame_path(template, n)) for n in numbers]


def read_sequence(io_cfg: config.SequenceIOConfig):
    """All frames of the 4D image, the trained frame numbers, and the masks and
    label maps of the trained frames, all on one grid."""
    frames = io.read_frames(io_cfg.img)
    numbers = io_cfg.frames or list(range(len(frames)))
    masks = read_frame_images(
        io_cfg.mask,
        numbers,
        lambda path: io.read_mask(path, io_cfg.mask_labels, io_cfg.mask_dilation_mm),
    )
    label_maps = read_frame_images(io_cfg.labels, numbers, labels.read_labels)
    grids = {f"frame_{n}": frames[n] for n in numbers}
    for name, images in [("mask", masks), ("labels", label_maps)]:
        for n, image in zip(numbers, images or [], strict=False):
            grids[f"{name}_{n}"] = image
    io.require_same_grid(**grids)
    return frames, numbers, masks, label_maps


def group_maps(label_maps: list[io.Image], groups: list[list[int]] | None):
    """Group index maps of each frame, and the groups (each label by default)."""
    if groups is None:
        ids = labels.numbered_names(*[m.array for m in label_maps])
        groups = [[label] for label in ids]
    return [labels.group_map(m.array, groups) for m in label_maps], groups


def train(cfg: config.SequenceExperiment, run_dir: pl.Path):
    """The frames and the training metrics; the trained network is saved with
    its losses in run_dir."""
    reg = cfg.registration.regularization
    frames, numbers, masks, label_maps = read_sequence(cfg.io)
    maps, groups = None, []
    if reg.jacobian_targets:
        maps, groups = group_maps(label_maps, reg.jacobian_target_groups)
    distance = cfg.registration.distance
    distances = None
    if distance.alpha > 0:
        distances = [
            labels.distance_channels(
                m.array, m.voxel_size_zyx, distance.groups, distance.clip_mm
            )
            for m in label_maps
        ]
    registrator = sequence.SequenceRegistrator(
        [io.clip_intensity(frames[n], cfg.io.intensity_clip).tensor() for n in numbers],
        numbers,
        cfg.registration,
        masks=None if masks is None else [m.array for m in masks],
        group_maps=maps,
        group_count=len(groups),
        distances=distances,
        voxel_size=frames[0].voxel_size_zyx,
        save_folder=run_dir,
    )
    training = common.timed_fit(registrator)
    registrator.save_networks()
    metrics = common.loss_metrics(registrator.loss_curves()) | training
    metrics["frames"] = numbers
    return frames, metrics


def run(cfg: config.SequenceExperiment, run_dir: pl.Path) -> dict:
    frames, metrics = train(cfg, run_dir)
    metrics["pairs"] = evaluate_pairs(cfg, frames, run_dir)
    return metrics


def evaluate_pairs(
    cfg: config.SequenceExperiment, frames: list[io.Image], run_dir: pl.Path
) -> dict:
    """Pair outputs of the network trained in run_dir, in
    run_dir/pair_<source>_<target>; returns each pair's landmark errors and,
    when labels are given, mean Dice, by pair."""
    summary = {}
    device = model.resolve_device(cfg.registration.train.device)
    for source_frame, target_frame in cfg.io.eval_pairs:
        pair_cfg = cfg.pair_experiment(source_frame, target_frame, run_dir)
        pair_dir = common.make_run_dir(run_dir, pair_cfg.io.run_name)
        common.save_config(pair_cfg, pair_dir)
        masks = register.read_masks(pair_cfg.io)
        source, target = frames[source_frame], frames[target_frame]
        io.require_same_grid(img_target=target, img_source=source, **masks)
        networks = inference.pair_networks(pair_cfg, run_dir, device)
        metrics = register.write_outputs(
            pair_cfg,
            networks,
            source,
            target,
            masks,
            pair_dir,
            {"networks_from": str(run_dir)},
        )
        common.write_metrics(metrics, pair_dir)
        errors = ("error_target_to_source_mm", "error_source_to_target_mm")
        pair_summary = {
            key: value
            for key, value in metrics.items()
            if key.startswith("landmarks_") and key.endswith(errors)
        }
        dice = ["dice_initial", "dice_target_to_source", "dice_source_to_target"]
        if dice[1] in metrics:
            pair_summary |= {key: metrics[key]["mean"] for key in dice}
        if pair_summary:
            summary[pair_cfg.io.run_name] = pair_summary
    return summary


def main(argv=None):
    cfg = with_frame_count(
        common.parse_experiment(
            config.SequenceExperiment, argv, "ftidir-register-sequence"
        )
    )
    common.run_experiment(cfg, run, cfg.io.out_dir, cfg.io.run_name)


if __name__ == "__main__":
    main()
