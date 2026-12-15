# System
import pathlib as pl

# Third Party
import numpy as np

# Internal
from ftidir import config, inference, io, labels, model
from ftidir.cli import common


def read_pair(io_cfg: config.PairIOConfig):
    """Read source and target, clipped to io_cfg.intensity_clip, and optional
    masks, all required on one voxel grid."""
    source, target = (
        io.clip_intensity(image, io_cfg.intensity_clip)
        for image in io.read_image_pair(
            io_cfg.img_source,
            io_cfg.img_source_frame,
            io_cfg.img_target,
            io_cfg.img_target_frame,
        )
    )
    masks = read_masks(io_cfg)
    io.require_same_grid(img_target=target, img_source=source, **masks)
    return source, target, masks


def read_masks(io_cfg: config.PairIOConfig) -> dict[str, io.Image]:
    return {
        name: io.read_mask(path, io_cfg.mask_labels, io_cfg.mask_dilation_mm)
        for name, path in [
            ("mask_source", io_cfg.mask_source),
            ("mask_target", io_cfg.mask_target),
        ]
        if path is not None
    }


def propagate_landmarks(network, other, landmarks, shape, inf):
    """Landmarks moved by network (zyx voxels), with the cycle uncertainty of
    other, the network of the opposite direction, in cycle mode."""
    if inf.mode == "forward":
        return inference.compute_landmarks(network, landmarks, shape), None
    return inference.propagate_landmarks_cycle(
        network, other, landmarks, shape, inf_order=inf.taylor_order
    )


def landmark_errors(
    propagated: np.ndarray, truth: np.ndarray, image: io.Image, snap: bool = False
) -> np.ndarray:
    """Distances in mm between landmarks (zyx voxels) on image's grid, with the
    propagated ones rounded to voxel indices if snap."""
    if snap:
        propagated = np.round(propagated)
    return np.linalg.norm(
        io.voxel_to_physical(image, propagated) - io.voxel_to_physical(image, truth),
        axis=-1,
    )


def error_summary(key: str, errors: np.ndarray) -> dict[str, float]:
    return {f"{key}_mm": float(errors.mean()), f"{key}_std_mm": float(errors.std())}


def landmark_metrics(
    networks: dict,
    io_cfg: config.PairIOConfig,
    inf: config.InferenceConfig,
    name: str,
    source: io.Image,
    target: io.Image,
    run_dir: pl.Path,
) -> dict:
    """Landmark set name of the target propagated into the source (written as
    propagated_<name>_target_to_source.csv) with its cycle uncertainty and,
    when the source has the set, the errors before registration (initial) and
    of the target set moved into the source (error_target_to_source) and the
    source set into the target (error_source_to_target)."""

    def read(paths, image):
        return io.read_landmarks(paths[name], image, physical=io_cfg.landmarks_physical)

    shape = target.array.shape
    target_to_source = networks["target_to_source"]
    source_to_target = networks["source_to_target"]
    in_target = read(io_cfg.landmarks, target)
    propagated, uncertainty = propagate_landmarks(
        target_to_source, source_to_target, in_target, shape, inf
    )
    io.write_landmarks(
        run_dir / f"propagated_{name}_target_to_source.csv",
        io.voxel_to_physical(source, propagated)
        if io_cfg.landmarks_physical
        else propagated,
    )
    metrics = {"count": len(in_target)}
    if uncertainty is not None:
        uncertainty_mm = io.voxel_displacement_to_physical(source, uncertainty)
        metrics["uncertainty_target_to_source_vox"] = float(
            np.linalg.norm(uncertainty, axis=-1).mean()
        )
        metrics["uncertainty_target_to_source_mm"] = float(
            np.linalg.norm(uncertainty_mm, axis=-1).mean()
        )
    if name in io_cfg.landmarks_source:
        in_source = read(io_cfg.landmarks_source, source)
        if len(in_source) != len(in_target):
            raise ValueError(f"landmark set {name} differs in length between images")
        back, _ = propagate_landmarks(
            source_to_target, target_to_source, in_source, shape, inf
        )
        snap = io_cfg.landmarks_snap
        metrics |= error_summary(
            "initial", landmark_errors(in_target, in_source, source)
        )
        metrics |= error_summary(
            "error_target_to_source",
            landmark_errors(propagated, in_source, source, snap),
        )
        metrics |= error_summary(
            "error_source_to_target",
            landmark_errors(back, in_target, target, snap),
        )
    return {f"landmarks_{name}_{key}": value for key, value in metrics.items()}


def make_registrator(
    cfg: config.PairExperiment,
    source: io.Image,
    target: io.Image,
    masks: dict,
    run_dir: pl.Path,
):
    return model.PairRegistrator(
        source.tensor(),
        target.tensor(),
        cfg.registration,
        target_mask=masks["mask_target"].array if "mask_target" in masks else None,
        source_mask=masks["mask_source"].array if "mask_source" in masks else None,
        voxel_size=target.voxel_size_zyx,
        save_folder=run_dir,
    )


def train(cfg: config.PairExperiment, run_dir: pl.Path):
    """The trained networks by direction, saved with the losses, the images,
    the masks and the training metrics."""
    model.check_pair_training(cfg.registration)
    source, target, masks = read_pair(cfg.io)
    registrator = make_registrator(cfg, source, target, masks, run_dir)
    training = common.timed_fit(registrator)
    registrator.save_networks()
    metrics = common.loss_metrics(registrator.loss_curves()) | training
    return registrator.directions(), source, target, masks, metrics


def run(cfg: config.PairExperiment, run_dir: pl.Path) -> dict:
    networks, source, target, masks, metrics = train(cfg, run_dir)
    return write_outputs(cfg, networks, source, target, masks, run_dir, metrics)


def write_outputs(
    cfg: config.PairExperiment,
    networks: dict,
    source: io.Image,
    target: io.Image,
    masks: dict[str, io.Image],
    run_dir: pl.Path,
    metrics: dict,
) -> dict:
    """Landmarks, full volumes and label metrics of a pair's networks by
    direction (inference.ROLES)."""
    io_cfg, inf = cfg.io, cfg.inference
    for name in io_cfg.landmarks:
        metrics |= landmark_metrics(
            networks, io_cfg, inf, name, source, target, run_dir
        )

    volumes = {}
    if inf.save_full_images:
        device = model.resolve_device(cfg.registration.train.device)
        volumes = inference.full_volumes(networks, inf, source, target, masks, device)
        if inf.keep_full_images:
            for name, image in volumes.items():
                io.write_image(image, run_dir / f"{name}.nii.gz")
    if io_cfg.labels_source is not None:
        fields = (volumes["field_target_to_source"], volumes["field_source_to_target"])
        metrics.update(label_metrics(io_cfg, run_dir, fields))

    return metrics


def label_metrics(
    io_cfg: config.PairIOConfig,
    run_dir: pl.Path,
    fields: tuple[io.Image, io.Image],
) -> dict:
    """Label metrics of the (target_to_source, source_to_target) fields
    (labels.evaluate_fields); writes warped_labels_<direction>.nii.gz.
    Structures absent from both label maps are None."""
    source = labels.read_labels(io_cfg.labels_source)
    target = labels.read_labels(io_cfg.labels_target)
    target_to_source, source_to_target = fields
    io.require_same_grid(
        field_target_to_source=field_grid(target_to_source), labels_target=target
    )
    io.require_same_grid(
        field_source_to_target=field_grid(source_to_target), labels_source=source
    )
    names = labels.names_or_numbered(
        config.evaluated_names(io_cfg), source.array, target.array
    )
    metrics, warped = labels.evaluate_fields(
        source, target, target_to_source, source_to_target, names
    )
    for direction, image in warped.items():
        io.write_image(image, run_dir / f"warped_labels_{direction}.nii.gz")
    return {key: common.none_for_nan(scores) for key, scores in metrics.items()}


def field_grid(field: io.Image) -> io.Image:
    """The grid of a displacement field, without its vector axis."""
    return field.with_array(field.array[..., 0])


def main(argv=None):
    cfg = common.parse_experiment(config.PairExperiment, argv, "ftidir-register")
    common.run_experiment(cfg, run, cfg.io.out_dir, cfg.io.run_name)


if __name__ == "__main__":
    main()
