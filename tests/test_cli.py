# System
import csv
import json

# Third Party
import numpy as np
import pytest

# Internal
import tests.helpers as helpers
from ftidir import config, energy, io, labels
from ftidir.cli import (
    aggregate,
    infer,
    register,
    sequence,
    study,
    surface,
)

SHAPE = (12, 14, 16)
TINY_TRAINING = """
[registration.network]
layers = [3, 16, 16, 3]

[registration.train]
epochs = 3
batch_size = 256
device = "cpu"
"""


def blob(center):
    return helpers.gaussian_blob(center, SHAPE).astype(np.float32)


def oblique(array):
    return helpers.oblique_image(array.astype(np.float32))


def label_map(center):
    """Two nested structures around the blob's center."""
    return (blob(center) > 0.5).astype(int) + (blob(center) > 0.8)


def read_metrics(run_dir):
    return json.loads((run_dir / "metrics.json").read_text())


@pytest.fixture
def pair_config(tmp_path):
    io.write_image(oblique(blob((5, 7, 8))), tmp_path / "source.nii.gz")
    io.write_image(oblique(blob((7, 7, 8))), tmp_path / "target.nii.gz")
    io.write_image(oblique(np.ones(SHAPE)), tmp_path / "mask.nii.gz")
    for name, center in [("source", (5, 7, 8)), ("target", (7, 7, 8))]:
        io.write_image(oblique(label_map(center)), tmp_path / f"labels_{name}.nii.gz")
    np.savetxt(tmp_path / "landmarks.csv", [[7, 7, 8], [6, 7, 8]], delimiter=",")
    np.savetxt(tmp_path / "source.csv", [[5, 7, 8], [4, 7, 8]], delimiter=",")
    path = tmp_path / "pair.toml"
    path.write_text(
        f"""
[io]
img_source = "{tmp_path / "source.nii.gz"}"
img_target = "{tmp_path / "target.nii.gz"}"
mask_target = "{tmp_path / "mask.nii.gz"}"
landmarks = {{ points = "{tmp_path / "landmarks.csv"}" }}
landmarks_source = {{ points = "{tmp_path / "source.csv"}" }}
out_dir = "{tmp_path / "runs"}"

[inference]
save_full_images = true
"""
        + TINY_TRAINING
    )
    return path


def only_run_dir(out_dir):
    (run_dir,) = out_dir.iterdir()
    return run_dir


def test_register_writes_outputs_with_target_geometry(pair_config, tmp_path):
    register.main([str(pair_config)])

    run_dir = only_run_dir(tmp_path / "runs")
    metrics = read_metrics(run_dir)
    target = io.read_image(tmp_path / "target.nii.gz")
    field = io.read_displacement_field(run_dir / "field_target_to_source.nii.gz")
    warped = io.read_image(run_dir / "warped_target_to_source.nii.gz")

    assert metrics["landmarks_points_count"] == 2
    assert metrics["landmarks_points_initial_mm"] == pytest.approx(5.0)
    assert {
        "landmarks_points_error_target_to_source_mm",
        "landmarks_points_error_source_to_target_mm",
    } <= set(metrics)
    assert (run_dir / "propagated_points_target_to_source.csv").exists()
    assert field.array.shape == (*SHAPE, 3)
    assert io.same_grid(field.with_array(field.array[..., 0]), target)
    assert io.same_grid(warped, target)
    reloaded = config.load_config(
        config.PairExperiment, run_dir / "config.resolved.toml"
    )
    assert reloaded.registration.train.epochs == 3


def samples_inside(field):
    """Voxels whose displaced point is inside the grid; outside it the network
    blends with zero padding while itk returns 0."""
    grid = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1)
    points = io.voxel_to_physical(field, grid) + field.array
    voxels = io.physical_to_voxel(field, points)
    return np.all((voxels >= 0) & (voxels <= np.array(SHAPE) - 1), -1)


def test_saved_field_warps_source_like_the_network(pair_config, tmp_path):
    register.main([str(pair_config)])

    run_dir = only_run_dir(tmp_path / "runs")
    field = io.read_displacement_field(run_dir / "field_target_to_source.nii.gz")
    warped = labels.warp(io.read_image(tmp_path / "source.nii.gz"), field)
    expected = io.read_image(run_dir / "warped_target_to_source.nii.gz")
    inside = samples_inside(field)
    assert inside.mean() > 0.5
    np.testing.assert_allclose(warped.array[inside], expected.array[inside], atol=1e-5)


def test_register_forward_mode_is_one_way(pair_config, tmp_path):
    register.main(
        [
            str(pair_config),
            "--inference.mode",
            "forward",
            "--registration.cycle.alpha",
            "0",
        ]
    )

    run_dir = only_run_dir(tmp_path / "runs")
    metrics = read_metrics(run_dir)
    assert metrics["landmarks_points_count"] == 2
    assert "landmarks_points_error_target_to_source_mm" in metrics
    assert "landmarks_points_uncertainty_target_to_source_mm" not in metrics
    assert "cycle_loss_final" not in metrics
    assert (run_dir / "propagated_points_target_to_source.csv").exists()
    assert (run_dir / "field_target_to_source.nii.gz").exists()
    assert not list(run_dir.glob("uncertainty_mm_*"))


def test_register_rejects_images_on_different_grids(pair_config, tmp_path):
    shifted = oblique(blob((5, 7, 8)))
    io.write_image(
        io.Image(shifted.array, shifted.spacing, shifted.origin + 5, shifted.direction),
        tmp_path / "source.nii.gz",
    )

    with pytest.raises(ValueError, match="same voxel grid"):
        register.main([str(pair_config)])


def oblique_4d(frames):
    frame = oblique(frames[0])
    direction = np.eye(4)
    direction[:3, :3] = frame.direction
    return io.Image(
        array=np.stack(frames).astype(np.float32),
        spacing=np.append(frame.spacing, 1.0),
        origin=np.append(frame.origin, 0.0),
        direction=direction,
    )


def test_register_reads_frames_of_4d_image(tmp_path):
    io.write_image(
        oblique_4d([blob((5, 7, 8)), blob((6, 7, 8)), blob((7, 7, 8))]),
        tmp_path / "4d.nii.gz",
    )
    path = tmp_path / "4d.toml"
    path.write_text(
        f"""
[io]
img_source = "{tmp_path / "4d.nii.gz"}"
img_target = "{tmp_path / "4d.nii.gz"}"
img_source_frame = 0
img_target_frame = 2
out_dir = "{tmp_path / "runs"}"

[inference]
save_full_images = true
"""
        + TINY_TRAINING
    )

    register.main([str(path)])

    run_dir = only_run_dir(tmp_path / "runs")
    warped = io.read_image(run_dir / "warped_target_to_source.nii.gz")
    assert io.same_grid(warped, oblique(blob((7, 7, 8))))


def label_overrides(tmp_path):
    return [
        "--io.labels_source",
        str(tmp_path / "labels_source.nii.gz"),
        "--io.labels_target",
        str(tmp_path / "labels_target.nii.gz"),
    ]


def test_register_reports_label_dice(pair_config, tmp_path):
    register.main([str(pair_config), *label_overrides(tmp_path)])

    run_dir = only_run_dir(tmp_path / "runs")
    metrics = read_metrics(run_dir)
    assert set(metrics["dice_target_to_source"]) == {"1", "2", "mean"}
    assert metrics["dice_initial"]["mean"] < 1
    assert 0 <= metrics["folded_fraction"]["target_to_source"] <= 1
    assert metrics["train_seconds"] > 0
    assert io.same_grid(
        io.read_image(run_dir / "warped_labels_target_to_source.nii.gz"),
        io.read_image(tmp_path / "target.nii.gz"),
    )


def test_register_masks_with_selected_labels(pair_config, tmp_path):
    register.main(
        [
            str(pair_config),
            "--io.mask_target",
            str(tmp_path / "labels_target.nii.gz"),
            "--io.mask_labels",
            "[2]",
            "--io.mask_dilation_mm",
            "1.5",
        ]
    )

    run_dir = only_run_dir(tmp_path / "runs")
    mask = io.read_mask(tmp_path / "labels_target.nii.gz", [2], 1.5)
    label_2 = io.read_image(tmp_path / "labels_target.nii.gz").array == 2
    # Inference samples the mask trilinearly with a > 0 test, so rounding can
    # extend it by one voxel.
    one_voxel_margin = io.dilate(mask, np.linalg.norm(mask.spacing)).array > 0
    field = io.read_displacement_field(run_dir / "field_target_to_source.nii.gz").array
    moved = np.linalg.norm(field, axis=-1) > 0
    assert mask.array.sum() > label_2.sum()
    assert moved[mask.array > 0].all()
    assert not moved[~one_voxel_margin].any()


def test_register_unmasked_outputs_cover_whole_grid(pair_config, tmp_path):
    register.main(
        [
            str(pair_config),
            "--io.mask_target",
            str(tmp_path / "labels_target.nii.gz"),
            "--inference.mask_outputs",
            "false",
        ]
    )

    run_dir = only_run_dir(tmp_path / "runs")
    field = io.read_displacement_field(run_dir / "field_target_to_source.nii.gz").array
    assert (np.linalg.norm(field, axis=-1) > 0).all()


def register_named(pair_config, *overrides):
    register.main([str(pair_config), "--io.run_name", "trained", *overrides])


def test_infer_reproduces_register_outputs(pair_config, tmp_path):
    register_named(pair_config, *label_overrides(tmp_path))
    trained_dir = tmp_path / "runs" / "trained"

    infer.main([str(trained_dir)])

    inferred_dir = tmp_path / "runs" / "trained_infer"
    trained = read_metrics(trained_dir)
    inferred = read_metrics(inferred_dir)
    assert inferred.pop("networks_from") == str(trained_dir)
    assert inferred == trained
    for name in [
        "warped_source_to_target.nii.gz",
        "uncertainty_mm_target_to_source.nii.gz",
    ]:
        np.testing.assert_array_equal(
            io.read_image(inferred_dir / name).array,
            io.read_image(trained_dir / name).array,
        )
    np.testing.assert_array_equal(
        io.read_displacement_field(
            inferred_dir / "field_target_to_source.nii.gz"
        ).array,
        io.read_displacement_field(trained_dir / "field_target_to_source.nii.gz").array,
    )


def test_infer_forward_mode_on_cycle_trained_networks(pair_config, tmp_path):
    register_named(pair_config)

    infer.main(
        [
            str(tmp_path / "runs" / "trained"),
            "--inference.mode",
            "forward",
            "--io.run_name",
            "forward",
        ]
    )

    run_dir = tmp_path / "runs" / "forward"
    trained = read_metrics(tmp_path / "runs" / "trained")
    metrics = read_metrics(run_dir)
    assert metrics["loss_final"] == trained["loss_final"]
    assert "landmarks_points_uncertainty_target_to_source_mm" not in metrics
    assert not list(run_dir.glob("uncertainty_mm_*"))


def test_infer_rejects_registration_overrides(pair_config, tmp_path):
    register_named(pair_config)

    with pytest.raises(SystemExit):
        infer.main(
            [str(tmp_path / "runs" / "trained"), "--registration.train.epochs", "9"]
        )


def test_pair_training_rejects_time_encoding(pair_config, tmp_path):
    cfg = config.load_config(
        config.PairExperiment,
        pair_config,
        [
            "--registration.network.layers",
            "[7, 16, 16, 3]",
            "--registration.network.time_encoding",
            "periodic",
            "--io.img_source_frame",
            "0",
            "--io.img_target_frame",
            "1",
        ],
    )

    with pytest.raises(ValueError, match="trained only by a sequence"):
        register.run(cfg, tmp_path / "run")


CENTERS = [(5, 7, 8), (6, 7, 8), (7, 7, 8)]
SEQUENCE_TRAINING = TINY_TRAINING.replace(
    "layers = [3, 16, 16, 3]",
    'layers = [7, 16, 16, 3]\ntime_encoding = "periodic"',
)


def write_sequence_images(tmp_path):
    io.write_image(oblique_4d([blob(c) for c in CENTERS]), tmp_path / "4d.nii.gz")
    for frame, center in enumerate(CENTERS):
        io.write_image(oblique(label_map(center)), tmp_path / f"labels_{frame}.nii.gz")


def test_register_sequence_evaluates_pairs(tmp_path):
    write_sequence_images(tmp_path)
    for frame in [0, 2]:
        np.savetxt(tmp_path / f"points_{frame}.csv", [CENTERS[frame]], delimiter=",")
    path = tmp_path / "sequence.toml"
    path.write_text(
        f"""
[io]
img = "{tmp_path / "4d.nii.gz"}"
mask = "{tmp_path / "labels_{frame}.nii.gz"}"
mask_dilation_mm = 3
labels = "{tmp_path / "labels_{frame}.nii.gz"}"
eval_pairs = [[0, 2], [1, 0]]
landmarks = {{ points = "{tmp_path / "points_{frame}.csv"}" }}
out_dir = "{tmp_path / "runs"}"
run_name = "sequence"

[inference]
save_full_images = true
mask_outputs = false

[registration.regularization]
jacobian_targets = true
"""
        + SEQUENCE_TRAINING
    )

    sequence.main([str(path)])

    run_dir = tmp_path / "runs" / "sequence"
    metrics = read_metrics(run_dir)
    assert metrics["frames"] == [0, 1, 2]
    assert set(metrics["pairs"]) == {"pair_0_2", "pair_1_0"}
    pair_dir = run_dir / "pair_0_2"
    pair_metrics = read_metrics(pair_dir)
    assert (
        metrics["pairs"]["pair_0_2"]["dice_target_to_source"]
        == pair_metrics["dice_target_to_source"]["mean"]
    )
    assert (
        metrics["pairs"]["pair_0_2"]["landmarks_points_error_target_to_source_mm"]
        == pair_metrics["landmarks_points_error_target_to_source_mm"]
    )
    assert (
        "landmarks_points_error_target_to_source_mm" not in metrics["pairs"]["pair_1_0"]
    )
    assert (run_dir / "pair_1_0" / "propagated_points_target_to_source.csv").exists()
    field = io.read_displacement_field(pair_dir / "field_target_to_source.nii.gz")
    assert io.same_grid(field.with_array(field.array[..., 0]), oblique(blob((7, 7, 8))))
    assert (pair_dir / "config.resolved.toml").exists()
    for saved, cls in [
        (run_dir, config.SequenceExperiment),
        (pair_dir, config.PairExperiment),
    ]:
        cfg = config.load_config(cls, saved / "config.resolved.toml")
        assert cfg.registration.network.time_period == len(CENTERS)


@pytest.mark.parametrize(
    ("setting", "pairs"),
    [("", [(0, 1), (0, 2)]), ("eval_pairs = []\n", [])],
)
def test_frame_count_sets_period_and_defaults_pairs_to_frame_0(
    tmp_path, setting, pairs
):
    write_sequence_images(tmp_path)
    path = tmp_path / "sequence.toml"
    path.write_text(
        f'[io]\nimg = "{tmp_path / "4d.nii.gz"}"\n{setting}' + SEQUENCE_TRAINING
    )

    cfg = sequence.with_frame_count(config.load_config(config.SequenceExperiment, path))

    assert cfg.registration.network.time_period == len(CENTERS)
    assert cfg.io.eval_pairs == pairs


def test_register_sequence_rejects_an_explicit_time_period(tmp_path):
    write_sequence_images(tmp_path)
    path = tmp_path / "sequence.toml"
    path.write_text(f'[io]\nimg = "{tmp_path / "4d.nii.gz"}"\n' + SEQUENCE_TRAINING)

    with pytest.raises(ValueError, match="time_period"):
        sequence.main(
            [str(path), "--registration.network.time_period", str(len(CENTERS))]
        )


def write_study(tmp_path):
    write_sequence_images(tmp_path)
    shared = '\n[inference]\nsave_full_images = true\nmode = "forward"\n'
    (tmp_path / "pair.toml").write_text(
        '[io]\nimg_source = "x"\nimg_target = "x"\n' + shared + TINY_TRAINING
    )
    (tmp_path / "sequence.toml").write_text(
        '[io]\nimg = "x"\n' + shared + SEQUENCE_TRAINING
    )
    path = tmp_path / "study.toml"
    path.write_text(
        f"""
out_dir = "{tmp_path / "study"}"

[io]
img = "{tmp_path / "4d.nii.gz"}"
labels = "{tmp_path / "labels_{frame}.nii.gz"}"

[[subjects]]
name = "case"
reference_frames = [0]
overrides = ["--registration.train.seed", "7"]
method_overrides = {{ pairwise = ["--registration.train.batch_size", "50"] }}

[[methods]]
name = "4d"
kind = "sequence"
config = "{tmp_path / "sequence.toml"}"

[[methods]]
name = "pairwise"
kind = "pairwise"
config = "{tmp_path / "pair.toml"}"
overrides = ["--registration.train.epochs", "2"]
"""
    )
    return path


def test_study_runs_every_method_and_aggregates(tmp_path):
    path = write_study(tmp_path)

    study.main([str(path)])
    aggregate.main([str(path)])

    out_dir = tmp_path / "study"
    for method in ["4d", "pairwise"]:
        for pair in ["pair_0_1", "pair_0_2"]:
            assert (
                out_dir / "case" / method / pair / "field_target_to_source.nii.gz"
            ).exists()
    pair_cfg = config.load_config(
        config.PairExperiment,
        out_dir / "case" / "pairwise" / "pair_0_2" / "config.resolved.toml",
    )
    assert (pair_cfg.io.img_source_frame, pair_cfg.io.img_target_frame) == (0, 2)
    assert pair_cfg.registration.train.epochs == 2
    assert pair_cfg.registration.train.seed == 7
    assert pair_cfg.registration.train.batch_size == 50
    with open(out_dir / "results_pairs.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * 2
    with open(out_dir / "results_summary.csv") as f:
        summaries = {row["method"]: row for row in csv.DictReader(f)}
    assert set(summaries) == {"4d", "pairwise"}
    assert all(float(row["train_seconds"]) > 0 for row in summaries.values())
    assert (out_dir / "dice_case.png").exists()


def test_study_skips_finished_and_rejects_incomplete_runs(tmp_path):
    path = write_study(tmp_path)
    study.main([str(path), "--methods", "pairwise"])
    field = (
        tmp_path
        / "study"
        / "case"
        / "pairwise"
        / "pair_0_1"
        / "field_target_to_source.nii.gz"
    )
    written = field.stat().st_mtime_ns

    study.main([str(path), "--methods", "pairwise"])

    assert field.stat().st_mtime_ns == written
    (tmp_path / "study" / "case" / "4d").mkdir()
    with pytest.raises(FileExistsError, match="incomplete"):
        study.main([str(path), "--methods", "4d"])


def test_register_without_kept_volumes_keeps_metrics(pair_config, tmp_path):
    register.main(
        [
            str(pair_config),
            *label_overrides(tmp_path),
            "--inference.keep_full_images",
            "false",
        ]
    )

    run_dir = only_run_dir(tmp_path / "runs")
    assert not list(run_dir.glob("field_*")) and not list(run_dir.glob("warped_?w.*"))
    assert not list(run_dir.glob("uncertainty_mm_*"))
    assert (run_dir / "warped_labels_target_to_source.nii.gz").exists()
    assert "dice_target_to_source" in read_metrics(run_dir)


def test_infer_regenerates_fields_of_a_study_sequence_pair(tmp_path):
    path = write_study(tmp_path)
    path.write_text(
        path.read_text().replace(
            "[io]", 'overrides = ["--inference.keep_full_images", "false"]\n\n[io]'
        )
    )
    study.main([str(path), "--methods", "4d"])
    pair_dir = tmp_path / "study" / "case" / "4d" / "pair_0_2"
    assert not (pair_dir / "field_target_to_source.nii.gz").exists()

    infer.main(
        [str(pair_dir), "--inference.keep_full_images", "true", "--io.run_name", "x"]
    )

    inferred_dir = tmp_path / "study" / "case" / "4d" / "x"
    assert (inferred_dir / "field_target_to_source.nii.gz").exists()
    inferred = read_metrics(inferred_dir)
    stored = read_metrics(pair_dir)
    assert inferred["dice_target_to_source"] == stored["dice_target_to_source"]
    assert inferred["networks_from"] == stored["networks_from"]


def test_label_metrics_do_not_depend_on_keeping_volumes(pair_config, tmp_path):
    for keep, name in [("true", "kept"), ("false", "discarded")]:
        register.main(
            [
                str(pair_config),
                *label_overrides(tmp_path),
                "--inference.keep_full_images",
                keep,
                "--io.run_name",
                name,
            ]
        )

    kept, discarded = (
        read_metrics(tmp_path / "runs" / name) for name in ["kept", "discarded"]
    )
    for key in energy.KEYS:
        kept.pop(key), discarded.pop(key)
    assert kept == discarded


def test_pair_training_rejects_jacobian_targets(pair_config, tmp_path):
    cfg = config.load_config(
        config.PairExperiment,
        pair_config,
        [
            *label_overrides(tmp_path),
            "--registration.regularization.jacobian_targets",
            "true",
        ],
    )

    with pytest.raises(ValueError, match="jacobian_targets needs a sequence"):
        register.run(cfg, tmp_path / "run")


def test_tracked_surface_needs_no_consistency_run_first(tmp_path):
    path = write_study(tmp_path)
    path.write_text(
        path.read_text().replace("reference_frames = [0]", "reference_frames = [0, 2]")
    )
    study.main([str(path)])

    surface.main([str(path), "--tracked"])

    method_dir = tmp_path / "study" / "case"
    found = json.loads((method_dir / "4d" / "label_tracking_surface.json").read_text())
    assert set(found) == {"0_2", "2_0"}
    assert not (method_dir / "4d" / "label_tracking.json").exists()
    assert not (method_dir / "pairwise" / "label_tracking_surface.json").exists()
