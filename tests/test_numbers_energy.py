# System
import json
import pathlib as pl

# Internal
import experiments.numbers.energy as energy_numbers


def metrics(seconds: float, gpu: float) -> dict:
    return {
        "train_seconds": seconds,
        "train_gpu_joules": gpu,
        "train_cpu_joules": 30.0 * seconds,
    }


def write_run(root: pl.Path, dataset: str, method: str, run: dict):
    folder = root / dataset / "case" / method
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(run))
    return folder


def test_values_with_repeats(tmp_path: pl.Path):
    write_run(tmp_path, "popi", "ftidir", metrics(40.0, 150.0 * 40.0))
    write_run(tmp_path / "repeat-2", "popi", "ftidir", metrics(40.0, 160.0 * 40.0))
    write_run(
        tmp_path, "popi", energy_numbers.TEMPORAL, metrics(1200.0, 220.0 * 1200.0)
    )
    found = energy_numbers.read_runs(tmp_path)
    assert len(found["popi"]["ftidir"]) == 2
    values = energy_numbers.values(found)
    assert values["popi/ftidir/gpu-watts"] == "155"
    assert values["popi/temporal/gpu-watts"] == "220"
    assert values["popi/energy-ratio"] == f"{(250 * 1200) / (185 * 40):.0f}"


def test_unthrottled_watts_stops_at_first_throttle():
    ok = ["1200", "80", "Not Active", "Not Active", "Not Active"]
    rows = [ok + ["240"], ok + ["250"], ["1065", "89", "Active"] + ok[3:] + ["245"]]
    assert energy_numbers.unthrottled_watts(rows) == [240.0, 250.0]


def test_estimate_scales_by_counter_ratio(tmp_path: pl.Path):
    reference = write_run(tmp_path, "popi", "x", metrics(10.0, 1440.0))
    (reference / "gpu.csv").write_text(
        "1200, 80, Not Active, Not Active, Not Active, 160\n" * 10
    )
    found = energy_numbers.estimate([200.0] * 60, 120.0, reference)
    assert found["train_gpu_joules"] == 0.9 * 200.0 * 120.0
    assert found["train_cpu_joules"] == 30.0 * 120.0
