# System
import json
import pathlib as pl

# Third Party
import numpy as np

# Internal
import experiments.common.ccta_hd95 as ccta_hd95


def surface(pair: pl.Path, mean: float):
    pair.mkdir(parents=True, exist_ok=True)
    (pair / "surface.json").write_text(
        json.dumps({"hd95_target_to_source": {"mean": mean}})
    )


def test_run_values_wait_for_every_surface_then_average_the_other_frames(tmp_path):
    for frame, mean in [(1, 2.0), (2, 5.0)]:
        surface(tmp_path / f"pair_0_{frame}", mean)

    assert ccta_hd95.run_values(tmp_path, 2, 4) is None

    surface(tmp_path / "pair_0_3", 4.0)
    found = ccta_hd95.run_values(tmp_path, 2, 4)

    assert found[0] == 5.0
    assert np.isnan(found[1]) and np.isnan(found[2])
    assert found[3] == 3.0


def test_run_values_read_the_tracked_routes_to_es(tmp_path):
    for frame in [1, 2]:
        surface(tmp_path / f"pair_0_{frame}", 1.0)
    routes = {r: {"hd95": {"mean": v}} for r, v in [("forward", 6.0), ("reverse", 7.0)]}
    (tmp_path / "label_tracking_surface.json").write_text(json.dumps({"0_2": routes}))

    assert ccta_hd95.run_values(tmp_path, 2, 3)[1:3] == [6.0, 7.0]
