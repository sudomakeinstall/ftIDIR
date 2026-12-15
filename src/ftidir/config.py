# System
import pathlib as pl
import typing as ty

# Third Party
import pydantic as pc
import pydantic_settings as ps
import tomlkit as tk


class StrictModel(pc.BaseModel):
    model_config = pc.ConfigDict(extra="forbid")


class NetworkConfig(StrictModel):
    layers: list[int] = [3, 256, 256, 256, 3]
    omega: float = 32
    time_encoding: ty.Literal["none", "periodic"] = pc.Field(
        "none",
        description="periodic: one network of position and the sin/cos phases of "
        "both frames serves both directions (needs 4D frame indices)",
    )
    time_period: pc.PositiveFloat | None = pc.Field(
        None,
        description="frames per cycle for the periodic time encoding: the 4D "
        "image's frame count, set when a sequence is resolved, never by hand",
    )
    time_omega: pc.PositiveFloat = pc.Field(
        1.0,
        description="scale of the time encoding, i.e. the network's initial "
        "frequency in time relative to space",
    )
    displacement: ty.Literal["difference", "direct"] = pc.Field(
        "difference",
        description="periodic only: difference subtracts the output for the "
        "source frame's own phase, so a frame maps to itself exactly; direct "
        "takes the output alone (Temporal-IDIR)",
    )
    position_frequencies: pc.NonNegativeInt = pc.Field(
        0,
        description="harmonic encoding of position at this many "
        "frequencies 2^k (Temporal-IDIR uses 6); 0 feeds raw position",
    )
    position_anneal: float = pc.Field(
        0,
        ge=0,
        le=1,
        description="sequence only: fraction of training over which the "
        "position encoding's frequencies are faded in, coarse to fine (BARF); "
        "0 uses them all from the start",
    )
    skip_connection: bool = pc.Field(
        False,
        description="concatenate the input to the middle hidden layer's output",
    )
    output_init: ty.Literal["siren", "small"] = pc.Field(
        "siren",
        description="small initializes the output weights in "
        "+-1e-3 (Temporal-IDIR), so the initial displacement is near zero",
    )

    @property
    def input_dim(self) -> int:
        return 7 if self.time_encoding == "periodic" else 3

    @pc.model_validator(mode="after")
    def check_input_layer(self):
        if self.layers[0] != self.input_dim:
            raise ValueError(
                f"layers[0] must be {self.input_dim} for time_encoding "
                f"{self.time_encoding!r}"
            )
        return self

    @pc.model_validator(mode="after")
    def check_options_apply(self):
        if self.displacement == "direct" and self.time_encoding != "periodic":
            raise ValueError("displacement 'direct' needs time_encoding 'periodic'")
        if self.position_anneal and not self.position_frequencies:
            raise ValueError("position_anneal needs position_frequencies")
        return self


class OptimConfig(StrictModel):
    lr: float = pc.Field(1e-4, description="Adam's learning rate")
    schedule: ty.Literal["constant", "cosine", "step"] = pc.Field(
        "constant",
        description="cosine: decay the learning rate from lr to 0 over training; "
        "step: multiply it by step_gamma every step_every steps (Temporal-IDIR)",
    )
    step_every: pc.PositiveInt = 750
    step_gamma: pc.PositiveFloat = 0.5


class RegularizationConfig(StrictModel):
    jacobian: bool = pc.Field(True, description="symmetric jacobian (ccIDIR)")
    alpha_jacobian: float = 0.05
    jacobian_targets: bool = pc.Field(
        False,
        description="center the symmetric jacobian loss on each label group's "
        "volume ratio instead of 1 (needs io.labels_source/target)",
    )
    jacobian_target_groups: list[list[pc.PositiveInt]] | None = pc.Field(
        None, description="label ids pooled into one volume; each label if unset"
    )
    bending: bool = pc.Field(
        False, description="pair only: IDIR's bending energy penalty"
    )
    alpha_bending: float = pc.Field(
        1e-3, description="IDIR's published weight, 10 over its batch of 10,000"
    )

    @pc.model_validator(mode="after")
    def check_targets_have_jacobian(self):
        if self.jacobian_targets and not self.jacobian:
            raise ValueError("jacobian_targets needs the symmetric jacobian loss")
        return self


class CycleConfig(StrictModel):
    """Mean squared error in mm of mapping points there and back."""

    alpha: float = 1e-3
    alpha_ramp: bool = pc.Field(
        False, description="ramp alpha linearly from 0 over training"
    )


class ChainConfig(StrictModel):
    """Temporal-IDIR's temporal consistency (sequences only): the direct
    displacement of each point against the chains of one-frame steps forward
    and backward around the cycle to the same frame, as the mean distance
    between each two of the three ends in normalized coordinates."""

    alpha: float = pc.Field(0, ge=0, description="0 disables the term")
    alpha_ramp: bool = pc.Field(
        False, description="ramp alpha linearly from 0 over training"
    )


class DistanceConfig(StrictModel):
    """Temporal-IDIR's signed distance channel (sequences only): MSE between
    each label group's normalized signed distance (labels.signed_distance) of
    the target frame at the warped points and of the source frame at the
    points, averaged over the groups."""

    alpha: float = pc.Field(0, ge=0, description="0 disables the term")
    groups: list[list[pc.PositiveInt]] | None = pc.Field(
        None,
        description="label ids pooled into one channel each; one channel of "
        "every nonzero label if unset",
    )
    clip_mm: pc.PositiveFloat = pc.Field(
        20, description="outside distance at which the channel saturates"
    )


class TrainConfig(StrictModel):
    epochs: int = 1250
    batch_size: int = 10000
    seed: int = 42
    device: ty.Literal["auto", "cuda", "cpu"] = "auto"
    frame_weights: list[pc.NonNegativeFloat] | None = pc.Field(
        None,
        description="sequence only: relative probability of each frame being "
        "drawn as source or target of a point (uniform by default)",
    )

    @pc.model_validator(mode="after")
    def check_frame_weights(self):
        if self.frame_weights is not None and not any(self.frame_weights):
            raise ValueError("frame_weights needs a positive weight")
        return self


class RegistrationConfig(StrictModel):
    network: NetworkConfig = NetworkConfig()
    optim: OptimConfig = OptimConfig()
    regularization: RegularizationConfig = RegularizationConfig()
    cycle: CycleConfig = CycleConfig()
    chain: ChainConfig = ChainConfig()
    distance: DistanceConfig = DistanceConfig()
    train: TrainConfig = TrainConfig()


class InferenceConfig(StrictModel):
    mode: ty.Literal["cycle", "forward"] = pc.Field(
        "cycle",
        description="cycle: combine both networks (ccIDIR); "
        "forward: each network alone, one-way (IDIR)",
    )
    taylor_order: int = pc.Field(
        2, ge=1, le=2, description="Taylor order of the cycle inverse estimate"
    )
    batch_size: int = 20000
    save_full_images: bool = False
    keep_full_images: bool = pc.Field(
        True,
        description="false deletes the full fields, warped images and "
        "uncertainties once metrics are computed (ftidir-infer regenerates them)",
    )
    mask_outputs: bool = pc.Field(
        True,
        description="zero fields and warped images outside the masks; "
        "false evaluates the networks on the whole grid",
    )

    @property
    def field_order(self) -> int:
        """Taylor order for field inference; 0 evaluates each network alone."""
        return self.taylor_order if self.mode == "cycle" else 0


def check_run_name(name: str) -> str:
    """A run name must be a single path component inside out_dir."""
    if name in {"", ".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"run_name {name!r} is not a single directory name")
    return name


RunName = ty.Annotated[str, pc.AfterValidator(check_run_name)]
SetName = ty.Annotated[str, pc.StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]


class PairIOConfig(StrictModel):
    img_source: pl.Path
    img_target: pl.Path
    intensity_clip: tuple[float, float] | None = pc.Field(
        None, description="clip both images' intensities to [low, high]"
    )
    img_source_frame: int | None = pc.Field(
        None, ge=0, description="frame index when img_source is 4D"
    )
    img_target_frame: int | None = pc.Field(
        None, ge=0, description="frame index when img_target is 4D"
    )
    mask_source: pl.Path | None = None
    mask_target: pl.Path | None = None
    mask_labels: list[pc.PositiveInt] | None = pc.Field(
        None, description="label ids kept in both masks; all nonzero voxels if unset"
    )
    mask_dilation_mm: float = pc.Field(
        0, ge=0, description="dilate both masks by this physical distance"
    )
    landmarks: dict[SetName, pl.Path] = pc.Field(
        {},
        description="csv landmark sets in the target image by name, each "
        "propagated into the source as propagated_<name>_target_to_source.csv",
    )
    landmarks_source: dict[SetName, pl.Path] = pc.Field(
        {},
        description="the same sets in the source image, row for row, for the "
        "landmark errors of both directions",
    )
    landmarks_physical: bool = pc.Field(
        False, description="landmarks are xyz LPS mm points instead of zyx voxels"
    )
    landmarks_snap: bool = pc.Field(
        False,
        description="round propagated landmarks to voxel indices before the "
        "errors, as in the DIR-Lab evaluations of IDIR",
    )
    labels_source: pl.Path | None = pc.Field(
        None, description="label map on the source grid, for Dice evaluation"
    )
    labels_target: pl.Path | None = pc.Field(
        None, description="label map on the target grid, for Dice evaluation"
    )
    label_names: pl.Path | None = pc.Field(
        None, description="ITK-SNAP label description file; label ids if unset"
    )
    evaluated_labels: pl.Path | None = pc.Field(
        None,
        description="label description file of the structures evaluated, as "
        "labels.read_label_names reads it; label_names if unset",
    )
    out_dir: pl.Path = pl.Path("runs")
    run_name: RunName | None = pc.Field(
        None, description="run directory name under out_dir; a timestamp if unset"
    )

    @pc.model_validator(mode="after")
    def check_mask_options_have_masks(self):
        options_set = self.mask_labels is not None or self.mask_dilation_mm > 0
        if options_set and self.mask_source is None and self.mask_target is None:
            raise ValueError("mask_labels and mask_dilation_mm need a mask")
        return self

    @pc.model_validator(mode="after")
    def check_source_landmarks_have_targets(self):
        unpaired = set(self.landmarks_source) - set(self.landmarks)
        if unpaired:
            raise ValueError(f"landmarks_source sets {unpaired} are not in landmarks")
        return self

    @pc.model_validator(mode="after")
    def check_labels_paired(self):
        if (self.labels_source is None) != (self.labels_target is None):
            raise ValueError("labels_source and labels_target must be set together")
        return self


class ExperimentSettings(ps.BaseSettings):
    model_config = ps.SettingsConfigDict(extra="forbid", env_prefix="FTIDIR_")

    registration: RegistrationConfig = RegistrationConfig()
    inference: InferenceConfig = InferenceConfig()


class PairExperiment(ExperimentSettings):
    io: PairIOConfig

    @pc.model_validator(mode="after")
    def check_targets_have_labels(self):
        targets = self.registration.regularization.jacobian_targets
        if targets and self.io.labels_source is None:
            raise ValueError("jacobian_targets needs io.labels_source/target")
        return self

    @pc.model_validator(mode="after")
    def check_time_encoding_has_frames(self):
        periodic = self.registration.network.time_encoding == "periodic"
        frames = [self.io.img_source_frame, self.io.img_target_frame]
        if periodic and None in frames:
            raise ValueError("time_encoding needs img_source_frame/img_target_frame")
        return self

    @pc.model_validator(mode="after")
    def check_labels_have_fields(self):
        if self.io.labels_source is not None and not self.inference.save_full_images:
            raise ValueError("label evaluation needs inference.save_full_images")
        return self


def evaluated_names(io_cfg) -> pl.Path | None:
    """The label description file evaluation scores structures by."""
    return io_cfg.evaluated_labels or io_cfg.label_names


def frame_path(template: pl.Path | None, frame: int) -> pl.Path | None:
    return None if template is None else pl.Path(str(template).format(frame=frame))


class SequenceIOConfig(StrictModel):
    img: pl.Path = pc.Field(description="4D image")
    intensity_clip: tuple[float, float] | None = pc.Field(
        None, description="clip the intensities to [low, high]"
    )
    frames: list[pc.NonNegativeInt] | None = pc.Field(
        None, description="frames trained on; all frames if unset"
    )
    mask: pl.Path | None = pc.Field(
        None, description="per-frame mask path with a {frame} placeholder"
    )
    mask_labels: list[pc.PositiveInt] | None = pc.Field(
        None, description="label ids kept in the masks; all nonzero voxels if unset"
    )
    mask_dilation_mm: float = pc.Field(
        0, ge=0, description="dilate the masks by this physical distance"
    )
    labels: pl.Path | None = pc.Field(
        None,
        description="per-frame label map path with a {frame} placeholder, for "
        "Jacobian targets and Dice evaluation",
    )
    label_names: pl.Path | None = pc.Field(
        None, description="ITK-SNAP label description file; label ids if unset"
    )
    evaluated_labels: pl.Path | None = pc.Field(
        None,
        description="label description file of the structures evaluated, as "
        "labels.read_label_names reads it; label_names if unset",
    )
    landmarks: dict[SetName, pl.Path] = pc.Field(
        {},
        description="per-frame csv landmark sets by name, each path with a "
        "{frame} placeholder; rows correspond across frames, and a pair is "
        "evaluated on every set with files for both its frames",
    )
    landmarks_physical: bool = pc.Field(
        False, description="landmarks are xyz LPS mm points instead of zyx voxels"
    )
    landmarks_snap: bool = pc.Field(
        False,
        description="round propagated landmarks to voxel indices before the "
        "errors, as in the DIR-Lab evaluations of IDIR",
    )
    eval_pairs: list[tuple[pc.NonNegativeInt, pc.NonNegativeInt]] | None = pc.Field(
        None,
        description="(source, target) frame pairs evaluated after training; "
        "frame 0 with every other frame if unset, none if empty",
    )
    out_dir: pl.Path = pl.Path("runs")
    run_name: RunName | None = pc.Field(
        None, description="run directory name under out_dir; a timestamp if unset"
    )

    def pair_io(self, source: int, target: int, out_dir: pl.Path) -> PairIOConfig:
        """io of the pair run of frames source and target, in
        out_dir/pair_<source>_<target>."""
        return PairIOConfig(
            img_source=self.img,
            img_target=self.img,
            img_source_frame=source,
            img_target_frame=target,
            intensity_clip=self.intensity_clip,
            mask_source=frame_path(self.mask, source),
            mask_target=frame_path(self.mask, target),
            mask_labels=self.mask_labels,
            mask_dilation_mm=self.mask_dilation_mm,
            labels_source=frame_path(self.labels, source),
            labels_target=frame_path(self.labels, target),
            label_names=self.label_names,
            evaluated_labels=self.evaluated_labels,
            landmarks=self.frame_landmarks(target),
            landmarks_source={
                name: path
                for name, path in self.frame_landmarks(source).items()
                if name in self.frame_landmarks(target)
            },
            landmarks_physical=self.landmarks_physical,
            landmarks_snap=self.landmarks_snap,
            out_dir=out_dir,
            run_name=f"pair_{source}_{target}",
        )

    def frame_landmarks(self, frame: int) -> dict[str, pl.Path]:
        """The landmark sets with a file for frame."""
        paths = {
            name: frame_path(template, frame)
            for name, template in self.landmarks.items()
        }
        return {
            name: path for name, path in paths.items() if path.expanduser().exists()
        }

    @pc.model_validator(mode="after")
    def check_templates(self):
        for name in ["mask", "labels"]:
            path = getattr(self, name)
            if path is not None and "{frame}" not in str(path):
                raise ValueError(f"io.{name} needs a {{frame}} placeholder")
        for name, path in self.landmarks.items():
            if "{frame}" not in str(path):
                raise ValueError(f"io.landmarks.{name} needs a {{frame}} placeholder")
        return self

    @pc.model_validator(mode="after")
    def check_mask_options_have_masks(self):
        options_set = self.mask_labels is not None or self.mask_dilation_mm > 0
        if options_set and self.mask is None:
            raise ValueError("mask_labels and mask_dilation_mm need a mask")
        return self


class SequenceExperiment(ExperimentSettings):
    io: SequenceIOConfig

    @pc.model_validator(mode="after")
    def check_supported_registration(self):
        reg = self.registration
        if reg.network.time_encoding == "none":
            raise ValueError("a sequence needs registration.network.time_encoding")
        if reg.regularization.bending:
            raise ValueError("a sequence does not support the bending penalty")
        return self

    @pc.model_validator(mode="after")
    def check_targets_have_labels(self):
        targets = self.registration.regularization.jacobian_targets
        if targets and self.io.labels is None:
            raise ValueError("jacobian_targets needs io.labels")
        if self.registration.distance.alpha > 0 and self.io.labels is None:
            raise ValueError("registration.distance needs io.labels")
        return self

    @pc.model_validator(mode="after")
    def check_evaluation_has_fields(self):
        evaluated = self.io.labels is not None and self.io.eval_pairs
        if evaluated and not self.inference.save_full_images:
            raise ValueError("label evaluation needs inference.save_full_images")
        return self

    def pair_experiment(
        self, source: int, target: int, out_dir: pl.Path
    ) -> PairExperiment:
        """The pair run evaluating frames source and target of this sequence."""
        return PairExperiment(
            registration=self.registration,
            inference=self.inference,
            io=self.io.pair_io(source, target, out_dir),
        )


def reference_pairs(
    reference_frames: list[int], frame_count: int
) -> list[tuple[int, int]]:
    """Each reference frame paired with every other frame, each unordered pair
    once (a pair run evaluates both directions)."""
    pairs = []
    for reference in reference_frames:
        for frame in range(frame_count):
            if frame != reference and (frame, reference) not in pairs:
                pairs.append((reference, frame))
    return pairs


def consecutive_pairs(frame_count: int) -> list[tuple[int, int]]:
    """Each frame with the next, around the cycle."""
    return [(frame, (frame + 1) % frame_count) for frame in range(frame_count)]


def with_extra_pairs(
    pairs: list[tuple[int, int]], extra: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """pairs followed by those of extra whose frames no pair already joins."""
    joined = {frozenset(pair) for pair in pairs}
    return pairs + [pair for pair in extra if frozenset(pair) not in joined]


class StudyMethod(StrictModel):
    name: RunName
    kind: ty.Literal["sequence", "pairwise"] = pc.Field(
        description="sequence: one ftidir-register-sequence run; pairwise: one "
        "ftidir-register run per evaluated pair"
    )
    config: pl.Path = pc.Field(description="experiment TOML; its io is replaced")
    overrides: list[str] = pc.Field(
        [], description="config overrides, e.g. ['--registration.train.epochs', '5']"
    )
    io: dict = pc.Field({}, description="io fields set for this method")


class StudySubject(StrictModel):
    name: RunName
    reference_frames: list[pc.NonNegativeInt] = pc.Field(
        description="frames (e.g. ED, ES) each evaluated against every other frame"
    )
    io: dict = pc.Field({}, description="io fields of this subject")
    overrides: list[str] = pc.Field(
        [], description="config overrides for this subject, e.g. its frame count"
    )
    paired_frames: list[pc.NonNegativeInt] | None = pc.Field(
        None,
        description="frames the reference frames are evaluated against; every "
        "frame if unset",
    )
    tracking: bool = pc.Field(
        False,
        description="pairwise methods also train each consecutive frame pair, "
        "to track points around the cycle; these pairs are not evaluated",
    )
    method_overrides: dict[str, list[str]] = pc.Field(
        {},
        description="config overrides for one method on this subject, applied "
        "last, e.g. frame weights at its ED and ES",
    )


class StudyConfig(StrictModel):
    out_dir: pl.Path
    overrides: list[str] = pc.Field(
        [],
        description="config overrides applied first, then the subject's, the "
        "method's and the subject's for that method",
    )
    io: dict = pc.Field({}, description="io fields shared by every subject")
    subjects: list[StudySubject]
    methods: list[StudyMethod]

    @pc.model_validator(mode="after")
    def check_unique_names(self):
        for entries in [self.subjects, self.methods]:
            names = [entry.name for entry in entries]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate names in {names}")
        return self

    def check_selection(self, subjects: list[str] | None, methods: list[str] | None):
        """Stops if a selected subject or method is not in the study."""
        for selected, entries in [(subjects, self.subjects), (methods, self.methods)]:
            unknown = sorted(set(selected or []) - {entry.name for entry in entries})
            if unknown:
                raise ValueError(f"not in the study: {unknown}")

    def selected(
        self, subjects: list[str] | None, methods: list[str] | None
    ) -> list[tuple[StudySubject, StudyMethod]]:
        """Each (subject, method) of the selection, every one by default."""
        self.check_selection(subjects, methods)
        return [
            (subject, method)
            for subject in self.subjects
            if not subjects or subject.name in subjects
            for method in self.methods
            if not methods or method.name in methods
        ]

    def subject_io(
        self,
        subject: StudySubject,
        method: StudyMethod,
        eval_pairs: list[tuple[int, int]],
    ) -> SequenceIOConfig:
        """io of one subject and method: study, subject and method fields, with
        runs under out_dir/<subject>/<method>."""
        return SequenceIOConfig(
            **{**self.io, **subject.io, **method.io},
            eval_pairs=eval_pairs,
            out_dir=self.out_dir / subject.name,
            run_name=method.name,
        )


def load_study(path: pl.Path) -> StudyConfig:
    return StudyConfig(**tk.parse(pl.Path(path).read_text()).unwrap())


def load_config[T: ExperimentSettings](
    cls: type[T],
    path: pl.Path,
    overrides: list[str] | None = None,
    defaults: dict | None = None,
) -> T:
    """The experiment in path, its top-level sections filled from defaults
    where the file lacks them (e.g. the io of a config without data paths),
    then overridden by the CLI-style overrides."""
    data = (defaults or {}) | tk.parse(pl.Path(path).read_text()).unwrap()
    cli = ps.CliSettingsSource(cls, cli_prog_name=f"config overrides for {path}")
    return cls(**data, _cli_settings_source=cli(args=overrides or []))


def dump_config(config: ExperimentSettings) -> str:
    return tk.dumps(config.model_dump(mode="json", exclude_none=True))


def save_config(config: ExperimentSettings, path: pl.Path):
    pl.Path(path).write_text(dump_config(config))
