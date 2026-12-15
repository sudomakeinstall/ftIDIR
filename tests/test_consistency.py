# System

# Third Party
import numpy as np
import pytest
import torch as t

# Internal
import tests.helpers as helpers
from ftidir import config, consistency, model, sequence

COORDS = t.rand(100, 3) * 2 - 1


def test_inverse_error_is_zero_for_opposite_translations():
    errors = consistency.inverse_error(
        helpers.translation(0.1, -0.2, 0.3),
        helpers.translation(-0.1, 0.2, -0.3),
        COORDS,
    )

    assert t.allclose(errors, t.zeros_like(errors), atol=1e-6)


def test_transitivity_error_is_zero_for_composed_translations():
    errors = consistency.transitivity_error(
        helpers.translation(0.3, 0.1, 0),
        helpers.translation(0.1, 0, 0),
        helpers.translation(0.2, 0.1, 0),
        COORDS,
    )

    assert t.allclose(errors, t.zeros_like(errors), atol=1e-6)


def test_transitivity_error_recovers_a_perturbation():
    errors = consistency.transitivity_error(
        helpers.translation(0.35, 0.1, 0),
        helpers.translation(0.1, 0, 0),
        helpers.translation(0.2, 0.1, 0),
        COORDS,
    )

    assert t.allclose(errors, t.tensor([0.05, 0, 0]).expand_as(errors), atol=1e-6)


def test_error_stats_converts_to_mm():
    errors = t.tensor([[0.5, 0, 0], [0, 0.5, 0]])

    stats = consistency.error_stats(errors, (5, 5, 5), t.tensor([2.0, 1.0, 1.0]))

    assert stats["mean_mm"] == pytest.approx(1.5)
    assert stats["p95_mm"] == pytest.approx(1.95)


def test_sample_points_stay_in_the_mask():
    mask = np.zeros((5, 5, 5), np.uint8)
    mask[1:3, 2, 4] = 1

    points = consistency.sample_points(mask, 10, 0, "cpu")

    assert points.shape == (2, 3)
    np.testing.assert_allclose(sorted(points[:, 0].tolist()), [-0.5, 0])


def test_reference_paths_pass_through_the_other_reference():
    paths = consistency.reference_paths([0, 2], 4)

    assert paths == [(0, 2, 1), (0, 2, 3), (2, 0, 1), (2, 0, 3)]


def test_pair_network_file_picks_the_direction(tmp_path):
    (tmp_path / "pair_0_3").mkdir()
    for name in ["network_target_to_source.pth", "network_source_to_target.pth"]:
        (tmp_path / "pair_0_3" / name).touch()

    assert (
        consistency.pair_network_file(tmp_path, 0, 3).name
        == "network_source_to_target.pth"
    )
    assert (
        consistency.pair_network_file(tmp_path, 3, 0).name
        == "network_target_to_source.pth"
    )
    with pytest.raises(FileNotFoundError):
        consistency.pair_network_file(tmp_path, 0, 2)


def test_sequence_displacements_reproduce_the_trained_network(tmp_path):
    cfg = config.RegistrationConfig(
        network={
            "layers": [7, 16, 3],
            "time_encoding": "periodic",
            "time_period": 20,
            "time_omega": 0.5,
        },
        train={"epochs": 2, "batch_size": 32, "seed": 0, "device": "cpu"},
    )
    frames = [t.rand(8, 8, 8) for _ in range(3)]
    registrator = sequence.SequenceRegistrator(
        frames, [0, 1, 2], cfg, save_folder=tmp_path
    )
    registrator.fit()
    registrator.save_networks()

    displacement = consistency.sequence_displacements(
        cfg.network, tmp_path / model.SEQUENCE_NETWORK, "cpu"
    )

    times = t.ones(len(COORDS))
    with t.no_grad():
        expected = registrator.displacement(COORDS, 0 * times, 2 * times)
        np.testing.assert_allclose(
            displacement(0, 2)(COORDS), expected, rtol=1e-5, atol=1e-6
        )


def test_evaluate_with_exact_translations_has_zero_errors():
    shifts = {0: 0.0, 1: 0.1, 2: 0.3}
    displacement = helpers.shifts_displacement(shifts)

    results = consistency.evaluate(
        displacement,
        {frame: COORDS for frame in shifts},
        [0, 2],
        3,
        (5, 5, 5),
        t.ones(3),
    )

    assert len(results["inverse"]) == 6
    assert [entry["path"] for entry in results["transitivity"]] == [
        [0, 2, 1],
        [2, 0, 1],
    ]
    for entry in results["inverse"] + results["transitivity"]:
        assert entry["mean_mm"] == pytest.approx(0, abs=1e-5)


def test_correlation_ignores_offset_and_scale():
    a = t.rand(50)

    assert consistency.correlation(a, 2 * a + 3) == pytest.approx(1)
    assert consistency.correlation(a, -a) == pytest.approx(-1)


def bowl(center, size=9):
    """Image of (x - center)^2 along the first axis on a [-1, 1] grid."""
    x = t.linspace(-1, 1, size)
    return ((x - center) ** 2)[:, None, None].expand(size, size, size).contiguous()


def test_similarity_is_one_where_the_registration_undoes_the_motion():
    centers = {0: 0.0, 1: 0.25, 2: 0.5}
    images = [bowl(c) for c in centers.values()]
    grid = t.linspace(-0.5, 0.5, 5)
    coords = t.cartesian_prod(grid, grid, grid)
    displacement = helpers.shifts_displacement(centers)

    results = consistency.similarity(
        displacement, images, {frame: coords for frame in centers}, [0, 2]
    )

    assert [(r["at"], r["to"]) for r in results] == [
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (2, 1),
        (1, 2),
    ]
    for entry in results:
        assert entry["ncc"] == pytest.approx(1, abs=1e-5)
        assert entry["ncc_initial"] < 0.99


def test_drift_of_consistent_translations_is_zero():
    shifts = [0.0, 0.1, 0.3, 0.2]
    displacement = helpers.shifts_displacement(shifts)

    results = consistency.drift(displacement, COORDS, 1, 4, (5, 5, 5), t.ones(3))

    assert [r["frame"] for r in results] == [2, 3, 0, 1]
    for entry in results:
        assert entry["mean_mm"] == pytest.approx(0, abs=1e-5)


def test_drift_accumulates_steps_the_direct_registration_lacks():
    def displacement(at, to):
        return helpers.translation(0.5 if to == (at + 1) % 3 else 0.0, 0, 0)

    results = consistency.drift(displacement, COORDS, 0, 3, (5, 5, 5), t.ones(3))

    mm_per_unit = (5 - 1) / 2
    assert [r["mean_mm"] for r in results] == pytest.approx(
        [0, 1.0 * mm_per_unit, 1.5 * mm_per_unit], abs=1e-4
    )


def test_drift_never_asks_for_a_registration_from_a_frame_to_itself():
    def displacement(at, to):
        assert at != to
        return helpers.translation(0.0, 0, 0)

    results = consistency.drift(displacement, COORDS, 0, 3, (5, 5, 5), t.ones(3))

    assert results[-1]["mean_mm"] == pytest.approx(0)


def test_reverse_tracking_steps_back_around_the_cycle():
    steps = []

    def displacement(at, to):
        steps.append((at, to))
        return helpers.translation(0.0, 0, 0)

    frames = [
        frame
        for _, frame, *_ in consistency.tracked_positions(
            displacement, COORDS, 0, 4, direction=-1
        )
    ]

    assert frames == [3, 2, 1, 0]
    assert [step for step in steps if step[0] != 0][:3] == [(3, 2), (2, 1), (1, 0)]


def test_evaluate_uses_only_the_given_pairs():
    asked = set()

    def displacement(at, to):
        asked.add(frozenset((at, to)))
        return helpers.translation(0.0, 0, 0)

    results = consistency.evaluate(
        displacement,
        {frame: COORDS for frame in range(3)},
        [0, 2],
        3,
        (5, 5, 5),
        t.ones(3),
        pairs=[(0, 1), (0, 2)],
    )

    assert asked == {frozenset((0, 1)), frozenset((0, 2))}
    assert len(results["inverse"]) == 4
    assert results["transitivity"] == []


def test_drift_skips_frames_without_a_direct_registration():
    def displacement(at, to):
        assert (at, to) != (0, 2)
        return helpers.translation(0.0, 0, 0)

    results = consistency.drift(
        displacement, COORDS, 0, 4, (5, 5, 5), t.ones(3), direct_frames={1}
    )

    assert [r["frame"] for r in results] == [1, 0]


def test_pulled_back_follows_the_cycle_in_each_direction():
    visited = []

    def displacement(at, to):
        visited.append((at, to))
        return helpers.translation(0.1, 0, 0)

    position = consistency.pulled_back(displacement, COORDS, 2, 0, 4, -1)

    assert visited == [(2, 1), (1, 0)]
    assert t.allclose(position, COORDS + t.tensor([0.2, 0, 0]))
    visited.clear()
    consistency.pulled_back(displacement, COORDS, 2, 0, 4, 1)
    assert visited == [(2, 3), (3, 0)]


LABEL_SHAPE = (9, 9, 9)
UNIT = 2 / (LABEL_SHAPE[0] - 1)


def box_labels():
    labels = t.zeros(LABEL_SHAPE, dtype=t.uint8)
    labels[2:5, 3:6, 3:6] = 1
    return labels


def one_step_detour(at, to):
    """Identity registrations except 1 -> 0, which shifts two voxels along the
    first axis, so routes through it disagree with the others."""
    return helpers.translation(2 * UNIT if (at, to) == (1, 0) else 0.0, 0, 0)


def test_label_tracking_is_perfect_for_consistent_shifts():
    start_labels = box_labels()
    end_labels = t.roll(start_labels, 2, 0)
    displacement = helpers.shifts_displacement([0, UNIT, 2 * UNIT, UNIT])

    region = t.ones(LABEL_SHAPE, dtype=t.uint8)
    found = consistency.label_tracking(
        displacement, start_labels, end_labels, region, 0, 2, 4, {1: "A"}
    )

    assert found["direct"]["A"] == pytest.approx(1)
    assert found["forward"]["A"] == pytest.approx(1)
    assert found["reverse"]["A"] == pytest.approx(1)
    assert found["initial"]["A"] < 1


def test_label_tracking_separates_the_routes():
    start_labels = box_labels()

    found = consistency.label_tracking(
        one_step_detour,
        start_labels,
        start_labels,
        t.ones(LABEL_SHAPE, dtype=t.uint8),
        0,
        2,
        4,
        {1: "A"},
    )

    assert found["direct"]["A"] == pytest.approx(1)
    assert found["reverse"]["A"] == pytest.approx(1)
    assert found["forward"]["A"] == pytest.approx(1 / 3)


def test_carried_labels_cover_the_volume_and_separate_the_routes():
    start_labels = box_labels()

    carried = consistency.carried_labels(one_step_detour, start_labels, 0, 2, 4)

    assert np.array_equal(carried["direct"], start_labels.numpy())
    assert np.array_equal(carried["reverse"], start_labels.numpy())
    assert np.array_equal(carried["forward"], np.roll(start_labels.numpy(), -2, 0))


@pytest.mark.parametrize("order", [1, 2])
def test_taylor_displacements_meet_halfway_with_the_inverse_of_the_reverse(order):
    shift = t.tensor([0.1, -0.2, 0.05])
    networks = {
        (0, 1): lambda coords: coords,
        (1, 0): lambda coords: -0.5 * coords + shift,
    }
    displacement = consistency.taylor_displacements(
        lambda at, to: networks[(at, to)], order
    )(0, 1)

    with t.no_grad():
        moved = displacement(COORDS)

    assert t.allclose(moved, COORDS - shift, atol=1e-5)
    assert not moved.requires_grad


def test_nearest_is_zero_outside_the_grid():
    labels = t.arange(27, dtype=t.uint8).reshape(3, 3, 3)
    coords = t.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2, 0, 0]])

    assert consistency.nearest_labels(labels, coords).tolist() == [0, 26, 13, 0]
