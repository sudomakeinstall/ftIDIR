# System
import pathlib as pl

# Internal
from ftidir import energy


class Counter:
    def __init__(self, readings):
        self.readings = iter(readings)

    def read(self):
        return next(self.readings)

    def joules(self, start, end):
        return float(end - start)


def broken():
    raise PermissionError


def test_counter_delta_wraps():
    assert energy.counter_delta(5, 9, 10) == 4
    assert energy.counter_delta(8, 2, 10) == 5


def test_rapl_reads_and_wraps(tmp_path: pl.Path):
    (tmp_path / "max_energy_range_uj").write_text("9999999\n")
    (tmp_path / "energy_uj").write_text("9000000\n")
    rapl = energy.Rapl(tmp_path)
    start = rapl.read()
    (tmp_path / "energy_uj").write_text("1000000\n")
    assert rapl.joules(start, rapl.read()) == 2.0


def test_meter_records_counters_and_absent_ones():
    with energy.EnergyMeter(gpu=lambda: Counter([10, 25]), cpu=broken) as meter:
        pass
    assert meter.metrics["train_gpu_joules"] == 15.0
    assert meter.metrics["train_cpu_joules"] is None
    assert meter.metrics["train_seconds"] >= 0
