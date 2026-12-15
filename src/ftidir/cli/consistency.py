# System
import argparse
import dataclasses
import functools
import json
import pathlib as pl

# Third Party
import numpy as np
import torch as t

# Internal
from ftidir import config, consistency, folding, geometry, io, labels, model
from ftidir.cli import register
from ftidir.cli import study as study_cli


def inference_order(method_dir: pl.Path) -> int:
    """Taylor order of a method run's field inference, from its first pair's
    config if pairwise; 0 for its networks alone."""
    pairs = sorted(method_dir.glob("pair_*/config.resolved.toml"))
    if pairs:
        return config.load_config(config.PairExperiment, pairs[0]).inference.field_order
    path = method_dir / "config.resolved.toml"
    return config.load_config(config.SequenceExperiment, path).inference.field_order


def method_displacements(kind: str, method_dir: pl.Path, device, taylor: bool = False):
    """Displacements between frames from the networks of a method run of kind
    "sequence" or "pairwise", or with taylor from its own inference."""
    if kind == "pairwise":
        found = consistency.pairwise_displacements(method_dir, device)
    else:
        cfg = config.load_config(
            config.SequenceExperiment, method_dir / "config.resolved.toml"
        )
        found = consistency.sequence_displacements(
            cfg.registration.network, method_dir / model.SEQUENCE_NETWORK, device
        )
    order = inference_order(method_dir) if taylor else 0
    return consistency.taylor_displacements(found, order) if order else found


@t.no_grad()
def landmark_tracking(
    displacement,
    landmarks: dict[int, np.ndarray],
    start: int,
    frame_count: int,
    image: io.Image,
    snap: bool,
    device,
    direction: int = 1,
    direct_frames: set[int] | None = None,
) -> list[dict]:
    """Landmarks of frame start (zyx voxels, by frame) tracked through each
    consecutive frame once around the cycle, forward (direction 1) or in
    reverse (-1): after each step reaching a frame
    with landmarks, the errors in mm of the tracked and of the directly
    registered landmarks (only for frames of direct_frames, by default every
    frame), and of the start landmarks unregistered (initial)."""
    shape = image.array.shape
    coords = geometry.voxels_to_unit(landmarks[start], shape).to(device)
    registered = set(landmarks)
    if direct_frames is not None:
        registered &= direct_frames
    results = []
    for step, frame, tracked, direct in consistency.tracked_positions(
        displacement, coords, start, frame_count, direction, registered
    ):
        if frame not in landmarks:
            continue
        entry = {"step": step, "frame": frame}
        for key, moved in [
            ("tracked", tracked),
            ("direct", direct),
            ("initial", coords),
        ]:
            if moved is None:
                continue
            voxels = geometry.unit_to_voxels(moved, shape).cpu().numpy()
            errors = register.landmark_errors(
                voxels, landmarks[frame], image, snap and key != "initial"
            )
            entry |= register.error_summary(key, errors)
        results.append(entry)
    return results


def reference_label_tracking(
    displacement, seq_io: config.SequenceIOConfig, masks: dict, reference_frames, device
) -> dict:
    """consistency.label_tracking from each reference frame to each other, by
    "<start>_<end>", on the mask of the end frame."""
    frame_count = len(masks)
    label_maps = {
        frame: t.as_tensor(
            labels.read_labels(config.frame_path(seq_io.labels, frame)).array
        ).to(device)
        for frame in reference_frames
    }
    names = labels.names_or_numbered(
        config.evaluated_names(seq_io), *(m.cpu().numpy() for m in label_maps.values())
    )
    return {
        f"{start}_{end}": consistency.label_tracking(
            displacement,
            label_maps[start],
            label_maps[end],
            t.as_tensor(masks[end].array),
            start,
            end,
            frame_count,
            names,
        )
        for start in reference_frames
        for end in reference_frames
        if start != end
    }


def direct_frames(
    pairs: list[tuple[int, int]], start: int, kind: str
) -> set[int] | None:
    """Frames a pairwise method registers start to directly; None (every
    frame) for a sequence."""
    if kind == "sequence":
        return None
    return {b for a, b in pairs if a == start} | {a for a, b in pairs if b == start}


def is_finished(
    method: config.StudyMethod, method_dir: pl.Path, pairs: list[tuple[int, int]]
) -> bool:
    if method.kind == "sequence":
        return (method_dir / "metrics.json").exists()
    return all((method_dir / f"pair_{s}_{t}/metrics.json").exists() for s, t in pairs)


def output_path(method_dir: pl.Path, name: str, taylor: bool) -> pl.Path:
    return method_dir / f"{name}{'_taylor' if taylor else ''}.json"


def own_path(method_dir: pl.Path, name: str) -> pl.Path:
    """The output of a method run's own inference: with Taylor inference if
    it infers so (ftidir-consistency --taylor), else of its networks alone,
    as for a run without a saved config, which --taylor cannot evaluate."""
    saved = (method_dir / "config.resolved.toml").exists() or any(
        method_dir.glob("pair_*/config.resolved.toml")
    )
    taylor = saved and inference_order(method_dir) > 0
    return output_path(method_dir, name, taylor)


@dataclasses.dataclass
class MethodRun:
    """A method run of a study subject and what its outputs share, each input
    loaded when first needed."""

    subject: config.StudySubject
    method: config.StudyMethod
    seq_io: config.SequenceIOConfig
    frame_count: int
    pairs: list[tuple[int, int]]
    method_dir: pl.Path
    tracked: bool
    device: t.device
    taylor: bool
    point_count: int = 50000
    seed: int = 0

    @functools.cached_property
    def masks(self) -> dict[int, io.Image]:
        return {
            frame: io.read_mask(
                config.frame_path(self.seq_io.mask, frame),
                self.seq_io.mask_labels,
                self.seq_io.mask_dilation_mm,
            )
            for frame in range(self.frame_count)
        }

    @property
    def grid(self) -> io.Image:
        return self.masks[0]

    @property
    def voxel_size(self) -> t.Tensor:
        return t.tensor(self.grid.voxel_size_zyx, dtype=t.float32)

    @functools.cached_property
    def points(self) -> dict[int, t.Tensor]:
        return {
            frame: consistency.sample_points(
                mask.array, self.point_count, self.seed, self.device
            )
            for frame, mask in self.masks.items()
        }

    @functools.cached_property
    def displacement(self):
        return method_displacements(
            self.method.kind, self.method_dir, self.device, self.taylor
        )

    @functools.cached_property
    def landmarks(self) -> dict[str, dict[int, np.ndarray]]:
        """Each landmark set by frame, for the frames that have it."""
        return {
            name: {
                frame: io.read_landmarks(
                    self.seq_io.frame_landmarks(frame)[name],
                    self.masks[frame],
                    physical=self.seq_io.landmarks_physical,
                )
                for frame in range(self.frame_count)
                if name in self.seq_io.frame_landmarks(frame)
            }
            for name in self.seq_io.landmarks
        }

    def direct_frames(self, start: int) -> set[int] | None:
        return direct_frames(self.pairs, start, self.method.kind)


def method_run(
    study: config.StudyConfig,
    subject: config.StudySubject,
    method: config.StudyMethod,
    **options,
) -> MethodRun:
    """The run of method on subject; tracked for a sequence, or for a
    pairwise method of a tracked subject once its consecutive pairs are
    finished."""
    seq_io = study.subject_io(subject, method, [])
    frame_count = io.frame_count(seq_io.img)
    pairs = config.reference_pairs(subject.reference_frames, frame_count)
    if method.kind == "pairwise":
        pairs = study_cli.eval_pairs(subject, seq_io.img)
    method_dir = seq_io.out_dir.expanduser() / method.name
    tracked = method.kind == "sequence" or (
        subject.tracking
        and is_finished(
            method,
            method_dir,
            config.with_extra_pairs(pairs, config.consecutive_pairs(frame_count)),
        )
    )
    return MethodRun(
        subject, method, seq_io, frame_count, pairs, method_dir, tracked, **options
    )


def inverse_and_transitivity(run: MethodRun) -> dict:
    return consistency.evaluate(
        run.displacement,
        run.points,
        run.subject.reference_frames,
        run.frame_count,
        run.grid.array.shape,
        run.voxel_size,
        run.pairs,
    )


def pair_folding(run: MethodRun, pairs: list[tuple[int, int]]) -> list[dict]:
    masks = {frame: mask.array for frame, mask in run.masks.items()}
    return folding.evaluate(run.displacement, masks, pairs, run.device)


def ncc_similarity(run: MethodRun) -> list[dict]:
    images = [
        io.clip_intensity(frame, run.seq_io.intensity_clip).tensor().to(run.device)
        for frame in io.read_frames(run.seq_io.img)
    ]
    return consistency.similarity(
        run.displacement, images, run.points, run.subject.reference_frames, run.pairs
    )


def cycle_drift(run: MethodRun) -> dict:
    return {
        start: consistency.drift(
            run.displacement,
            run.points[start],
            start,
            run.frame_count,
            run.grid.array.shape,
            run.voxel_size,
            run.direct_frames(start),
        )
        for start in run.subject.reference_frames
    }


def labels_tracked(run: MethodRun) -> dict:
    return reference_label_tracking(
        run.displacement,
        run.seq_io,
        run.masks,
        run.subject.reference_frames,
        run.device,
    )


def landmarks_tracked(run: MethodRun, direction: int) -> dict:
    return {
        name: {
            start: landmark_tracking(
                run.displacement,
                landmarks,
                start,
                run.frame_count,
                run.grid,
                run.seq_io.landmarks_snap,
                run.device,
                direction,
                run.direct_frames(start),
            )
            for start in run.subject.reference_frames
            if start in landmarks
        }
        for name, landmarks in run.landmarks.items()
    }


def every_run(run: MethodRun) -> bool:
    return True


def is_tracked(run: MethodRun) -> bool:
    return run.tracked


def tracks_landmarks(run: MethodRun) -> bool:
    return run.tracked and bool(run.seq_io.landmarks)


def tracks_labels(run: MethodRun) -> bool:
    return run.tracked and run.seq_io.labels is not None


# Name, whether a run has it, and its results, in the order they are written
OUTPUTS = [
    ("consistency", every_run, inverse_and_transitivity),
    ("folding", every_run, lambda run: pair_folding(run, run.pairs)),
    (
        "folding_steps",
        is_tracked,
        lambda run: pair_folding(run, config.consecutive_pairs(run.frame_count)),
    ),
    ("similarity", every_run, ncc_similarity),
    ("drift", is_tracked, cycle_drift),
    ("label_tracking", tracks_labels, labels_tracked),
    ("tracking", tracks_landmarks, lambda run: landmarks_tracked(run, 1)),
    (
        "tracking_reverse",
        tracks_landmarks,
        lambda run: landmarks_tracked(run, -1),
    ),
]


def run_consistency(
    study: config.StudyConfig,
    subjects: list[str] | None = None,
    methods: list[str] | None = None,
    point_count: int = 50000,
    seed: int = 0,
    taylor: bool = False,
):
    """Write into each finished method run the OUTPUTS it has and lacks:
    consistency.json (inverse and transitivity errors), folding.json (folded
    voxels of both directions of each pair, over the mask of the frame each
    starts from), similarity.json (NCC after registration) and, for tracked
    runs, drift.json (tracking once around the cycle from each reference
    frame) and folding_steps.json (folding.json of each consecutive pair, the
    steps tracking chains) and, with landmarks, tracking.json and
    tracking_reverse.json (their errors along the way, around the cycle
    forward and in reverse) and, with label maps, label_tracking.json (Dice of
    each reference frame's labels carried to each other reference frame).
    With taylor, only for methods inferring fields by Taylor cycle inference,
    from that inference, into the same names ending in _taylor."""
    options = {
        "device": model.resolve_device("auto"),
        "taylor": taylor,
        "point_count": point_count,
        "seed": seed,
    }
    for subject, method in study.selected(subjects, methods):
        run = method_run(study, subject, method, **options)
        missing = [
            (path, results)
            for name, applies, results in OUTPUTS
            if applies(run)
            and not (path := output_path(run.method_dir, name, taylor)).exists()
        ]
        if not missing or not is_finished(method, run.method_dir, run.pairs):
            continue
        if taylor and not inference_order(run.method_dir):
            continue
        for path, results in missing:
            path.write_text(json.dumps(results(run), indent=2))
            print(f"Wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ftidir-consistency",
        description="Inverse-consistency and transitivity errors, folding and NCC "
        "after registration of each finished method run of a study, from the saved "
        "networks.",
    )
    parser.add_argument("manifest", type=pl.Path, help="study TOML file")
    parser.add_argument("--subjects", nargs="+", help="only these subjects")
    parser.add_argument("--methods", nargs="+", help="only these methods")
    parser.add_argument(
        "--points", type=int, default=50000, help="points sampled per frame"
    )
    parser.add_argument(
        "--taylor",
        action="store_true",
        help="from each method's Taylor cycle inference, into *_taylor.json; "
        "methods without it are skipped",
    )
    args = parser.parse_args(argv)
    run_consistency(
        config.load_study(args.manifest),
        args.subjects,
        args.methods,
        args.points,
        taylor=args.taylor,
    )


if __name__ == "__main__":
    main()
