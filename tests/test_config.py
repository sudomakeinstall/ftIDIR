# System
import pathlib as pl

# Third Party
import pydantic as pc
import pytest

# Internal
import tests.helpers as helpers
from ftidir import config

MINIMAL_PAIR = '[io]\nimg_source = "a.nii.gz"\nimg_target = "b.nii.gz"\n'


@pytest.fixture
def pair_toml(tmp_path):
    path = tmp_path / "pair.toml"
    path.write_text(MINIMAL_PAIR + "[registration.train]\nepochs = 10\n")
    return path


def load_pair(path, overrides=()):
    return config.load_config(config.PairExperiment, path, list(overrides))


BASE_CONFIGS = {
    "dirlab_pair.toml": config.PairExperiment,
    "dirlab_temporal_idir.toml": config.SequenceExperiment,
    "dirlab_ft_base.toml": config.SequenceExperiment,
}
# Configs without io, which the command line or a study manifest supplies
DATALESS_CONFIGS = ["ftidir.toml"]
MANIFESTS = sorted(
    path.name
    for path in helpers.CONFIGS.glob("*.toml")
    if path.name not in [*BASE_CONFIGS, *DATALESS_CONFIGS]
)


@pytest.mark.parametrize(("name", "cls"), BASE_CONFIGS.items())
def test_base_configs_load(name, cls):
    cfg = config.load_config(cls, helpers.CONFIGS / name)

    assert cfg.registration.train.seed == 42


@pytest.mark.parametrize("name", DATALESS_CONFIGS)
def test_dataless_configs_take_io_from_overrides_or_defaults(name):
    path = helpers.CONFIGS / name
    overridden = config.load_config(
        config.SequenceExperiment, path, ["--io.img", "a.nii.gz"]
    )
    defaulted = config.load_config(
        config.SequenceExperiment, path, defaults={"io": {"img": "a.nii.gz"}}
    )

    assert overridden == defaulted
    assert overridden.io.img == pl.Path("a.nii.gz")


def test_defaults_fill_only_sections_the_file_lacks(tmp_path):
    path = tmp_path / "seq.toml"
    path.write_text(
        '[io]\nimg = "file.nii.gz"\n'
        '[registration.network]\nlayers = [7, 64, 3]\ntime_encoding = "periodic"\n'
    )

    cfg = config.load_config(
        config.SequenceExperiment,
        path,
        defaults={"io": {"img": "default.nii.gz"}, "registration": {"network": {}}},
    )

    assert cfg.io.img == pl.Path("file.nii.gz")


@pytest.mark.parametrize("name", MANIFESTS)
def test_study_manifests_load(name):
    study = config.load_study(helpers.CONFIGS / name)

    assert study.subjects and study.methods


def test_round_trip_preserves_config(pair_toml, tmp_path):
    cfg = load_pair(pair_toml)
    saved = tmp_path / "resolved.toml"

    config.save_config(cfg, saved)

    assert config.load_config(config.PairExperiment, saved) == cfg


def test_resolved_config_lists_every_field(pair_toml):
    cfg = load_pair(pair_toml)

    dumped = config.dump_config(cfg)

    assert "alpha_jacobian = 0.05" in dumped
    assert "epochs = 10" in dumped


def test_cli_overrides_take_precedence(pair_toml):
    cfg = load_pair(
        pair_toml,
        [
            "--registration.train.epochs",
            "99",
            "--registration.cycle.alpha_ramp",
            "true",
        ],
    )

    assert cfg.registration.train.epochs == 99
    assert cfg.registration.train.batch_size == 10000
    assert cfg.registration.cycle.alpha_ramp is True


def test_unknown_toml_key_is_rejected(tmp_path):
    path = tmp_path / "typo.toml"
    path.write_text(MINIMAL_PAIR + "[registration.train]\nepoch = 10\n")

    with pytest.raises(pc.ValidationError):
        config.load_config(config.PairExperiment, path)


def test_unknown_cli_override_is_rejected(pair_toml):
    with pytest.raises(SystemExit):
        load_pair(pair_toml, ["--registration.epoch", "1"])


def test_invalid_choice_is_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text(MINIMAL_PAIR + '[registration.optim]\nname = "adamax"\n')

    with pytest.raises(pc.ValidationError):
        config.load_config(config.PairExperiment, path)


def test_missing_required_io_is_rejected(tmp_path):
    path = tmp_path / "empty.toml"
    path.write_text("")

    with pytest.raises(pc.ValidationError):
        config.load_config(config.PairExperiment, path)


def test_frames_default_to_none_and_parse(pair_toml):
    default = load_pair(pair_toml)
    framed = load_pair(
        pair_toml,
        ["--io.img_source_frame", "0", "--io.img_target_frame", "8"],
    )

    assert (default.io.img_source_frame, default.io.img_target_frame) == (None, None)
    assert (framed.io.img_source_frame, framed.io.img_target_frame) == (0, 8)


@pytest.mark.parametrize(("mode", "expected"), [("cycle", 2), ("forward", 0)])
def test_field_order_follows_mode(pair_toml, mode, expected):
    cfg = load_pair(pair_toml, ["--inference.mode", mode])

    assert cfg.inference.field_order == expected


LABELS = ["--io.labels_source", "a.nii.gz", "--io.labels_target", "b.nii.gz"]
TARGETS = ["--registration.regularization.jacobian_targets", "true"]
TIME_ENCODING = [
    "--registration.network.time_encoding",
    "periodic",
    "--registration.network.layers",
    "[7, 16, 3]",
]
FRAMES = ["--io.img_source_frame", "0", "--io.img_target_frame", "8"]
MASK = ["--io.mask_target", "m.nii.gz"]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        *[(["--io.run_name", name], None) for name in ["a/b", "..", ".", ""]],
        (["--io.img_source_frame", "-1"], None),
        (["--inference.mode", "backward"], None),
        (["--inference.taylor_order", "0"], None),
        (["--inference.taylor_order", "3"], None),
        (LABELS, "save_full_images"),
        (LABELS[:2] + ["--inference.save_full_images", "true"], "together"),
        (["--io.mask_labels", "[1]"], "need a mask"),
        (["--io.mask_dilation_mm", "5"], "need a mask"),
        ([*MASK, "--io.mask_labels", "[0]"], None),
        ([*MASK, "--io.mask_dilation_mm", "-1"], None),
        (TARGETS, "labels_source"),
        (
            [*TARGETS, "--registration.regularization.jacobian", "false"],
            "symmetric jacobian",
        ),
        (TIME_ENCODING[:2] + FRAMES, "layers"),
        (TIME_ENCODING, "img_source_frame"),
    ],
)
def test_invalid_pair_overrides_are_rejected(pair_toml, overrides, match):
    with pytest.raises(pc.ValidationError, match=match):
        load_pair(pair_toml, overrides)


def test_mask_labels_parse(pair_toml):
    cfg = load_pair(
        pair_toml,
        [
            *MASK,
            "--io.mask_labels",
            "[1,2,5,6]",
            "--io.mask_dilation_mm",
            "5",
        ],
    )

    assert cfg.io.mask_labels == [1, 2, 5, 6]
    assert cfg.io.mask_dilation_mm == 5


def test_jacobian_target_groups_parse(pair_toml):
    cfg = load_pair(
        pair_toml,
        [
            *TARGETS,
            *LABELS,
            "--inference.save_full_images",
            "true",
            "--registration.regularization.jacobian_target_groups",
            "[[6,8],[2]]",
        ],
    )

    assert cfg.registration.regularization.jacobian_target_groups == [[6, 8], [2]]


def test_time_encoding_parses(pair_toml):
    cfg = load_pair(pair_toml, TIME_ENCODING + FRAMES)

    assert cfg.registration.network.input_dim == 7


SEQUENCE = """
[io]
img = "4d.nii.gz"
mask = "seg/{frame}.nii.gz"
labels = "seg/{frame}.nii.gz"
mask_dilation_mm = 10
eval_pairs = [[0, 8]]
out_dir = "out"

[registration.network]
layers = [7, 16, 3]
time_encoding = "periodic"

[inference]
save_full_images = true
"""


@pytest.fixture
def sequence_toml(tmp_path):
    path = tmp_path / "sequence.toml"
    path.write_text(SEQUENCE)
    return path


def test_sequence_pair_experiment_fills_frame_paths(sequence_toml):
    cfg = config.load_config(config.SequenceExperiment, sequence_toml)

    pair = cfg.pair_experiment(0, 8, pl.Path("run"))

    assert (pair.io.img_source_frame, pair.io.img_target_frame) == (0, 8)
    assert pair.io.mask_source == pl.Path("seg/0.nii.gz")
    assert pair.io.labels_target == pl.Path("seg/8.nii.gz")
    assert pair.io.mask_dilation_mm == 10
    assert pair.io.out_dir / pair.io.run_name == pl.Path("run/pair_0_8")
    assert pair.registration == cfg.registration


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["--io.mask", "seg.nii.gz"], "placeholder"),
        (["--registration.network.time_encoding", "none"], "time_encoding"),
        (["--inference.save_full_images", "false"], "save_full_images"),
        (["--registration.regularization.bending", "true"], "bending"),
    ],
)
def test_invalid_sequence_is_rejected(sequence_toml, overrides, message):
    if overrides[0].endswith("time_encoding"):
        overrides = [*overrides, "--registration.network.layers", "[3, 16, 3]"]

    with pytest.raises(pc.ValidationError, match=message):
        config.load_config(config.SequenceExperiment, sequence_toml, overrides)


def test_sequence_targets_need_labels(tmp_path):
    path = tmp_path / "sequence.toml"
    path.write_text(
        SEQUENCE.replace('labels = "seg/{frame}.nii.gz"\n', "")
        + "[registration.regularization]\njacobian_targets = true\n"
    )

    with pytest.raises(pc.ValidationError, match="io.labels"):
        config.load_config(config.SequenceExperiment, path)


def test_reference_pairs_list_each_unordered_pair_once():
    pairs = config.reference_pairs([0, 2], 4)

    assert pairs == [(0, 1), (0, 2), (0, 3), (2, 1), (2, 3)]


STUDY = """
out_dir = "study"

[io]
mask_dilation_mm = 10
mask = "seg/{frame}.nii.gz"
img = "shared.nii.gz"

[[subjects]]
name = "a"
reference_frames = [0]
io = { img = "a.nii.gz" }

[[methods]]
name = "m"
kind = "sequence"
config = "seq.toml"
io = { frames = [0, 2] }
"""


def test_subject_io_merges_study_subject_and_method(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text(STUDY)
    study = config.load_study(path)

    seq_io = study.subject_io(study.subjects[0], study.methods[0], [(0, 1)])

    assert seq_io.img == pl.Path("a.nii.gz")
    assert seq_io.frames == [0, 2]
    assert seq_io.mask_dilation_mm == 10
    assert seq_io.out_dir / seq_io.run_name == pl.Path("study/a/m")


def test_study_rejects_duplicate_names(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text(STUDY + STUDY[STUDY.index("[[methods]]") :])

    with pytest.raises(pc.ValidationError, match="duplicate"):
        config.load_study(path)


def test_study_rejects_unknown_selection(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text(STUDY)
    study = config.load_study(path)

    study.check_selection(["a"], ["m"])
    study.check_selection(None, None)
    with pytest.raises(ValueError, match="m n"):
        study.check_selection(None, ["m n"])
    with pytest.raises(ValueError, match="b"):
        study.check_selection(["b"], None)


def test_consecutive_pairs_close_the_cycle():
    assert config.consecutive_pairs(4) == [(0, 1), (1, 2), (2, 3), (3, 0)]


def test_with_extra_pairs_skips_frames_already_joined_in_either_order():
    pairs = config.with_extra_pairs([(0, 1), (2, 1)], [(0, 1), (1, 2), (2, 3)])

    assert pairs == [(0, 1), (2, 1), (2, 3)]


def test_direct_displacement_needs_time_encoding():
    with pytest.raises(pc.ValidationError, match="direct"):
        config.NetworkConfig(displacement="direct")


def test_source_landmark_sets_need_target_sets():
    with pytest.raises(pc.ValidationError, match="not in landmarks"):
        config.PairIOConfig(
            img_source="a.nii.gz",
            img_target="b.nii.gz",
            landmarks={"a": "a.csv"},
            landmarks_source={"b": "b.csv"},
        )


def test_sequence_landmark_sets_need_frame_placeholders(tmp_path):
    path = tmp_path / "sequence.toml"
    path.write_text(
        SEQUENCE.replace(
            "[registration", 'landmarks = { a = "a.csv" }\n\n[registration', 1
        )
    )

    with pytest.raises(pc.ValidationError, match="landmarks.a"):
        config.load_config(config.SequenceExperiment, path)


def test_pair_landmarks_keep_the_sets_with_files_for_both_frames(tmp_path):
    for name, frames in [("both", [0, 8]), ("target", [8]), ("source", [0])]:
        for frame in frames:
            (tmp_path / f"{name}_{frame}.csv").write_text("1,2,3\n")
    templates = {
        name: tmp_path / f"{name}_{{frame}}.csv"
        for name in ["both", "target", "source"]
    }
    io_cfg = config.SequenceIOConfig(
        img="4d.nii.gz", landmarks=templates, landmarks_snap=True
    )

    pair = io_cfg.pair_io(0, 8, tmp_path)

    assert pair.landmarks == {
        "both": tmp_path / "both_8.csv",
        "target": tmp_path / "target_8.csv",
    }
    assert pair.landmarks_source == {"both": tmp_path / "both_0.csv"}
    assert pair.landmarks_snap


def test_position_anneal_needs_position_encoding():
    with pytest.raises(pc.ValidationError, match="position_frequencies"):
        config.NetworkConfig(position_anneal=0.5)


def test_sequence_with_annealing_builds_pair_experiments(sequence_toml):
    cfg = config.load_config(
        config.SequenceExperiment,
        sequence_toml,
        [
            "--registration.network.position_frequencies",
            "6",
            "--registration.network.position_anneal",
            "0.5",
        ],
    )

    pair = cfg.pair_experiment(0, 8, pl.Path("run"))

    assert pair.registration.network.position_anneal == 0.5


def test_pair_io_carries_the_intensity_clip(tmp_path):
    seq_io = config.SequenceIOConfig(
        img=tmp_path / "img.nii.gz", intensity_clip=(-1024, 3071), out_dir=tmp_path
    )

    assert seq_io.pair_io(0, 1, tmp_path).intensity_clip == (-1024, 3071)


def test_evaluated_labels_default_to_the_label_names(tmp_path):
    seq_io = config.SequenceIOConfig(
        img=tmp_path / "img.nii.gz", label_names=tmp_path / "all.txt"
    )

    assert config.evaluated_names(seq_io) == tmp_path / "all.txt"


def test_pair_io_carries_the_evaluated_labels(tmp_path):
    seq_io = config.SequenceIOConfig(
        img=tmp_path / "img.nii.gz",
        label_names=tmp_path / "all.txt",
        evaluated_labels=tmp_path / "scored.txt",
    )

    pair_io = seq_io.pair_io(0, 1, tmp_path)

    assert config.evaluated_names(pair_io) == tmp_path / "scored.txt"
