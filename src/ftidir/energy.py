"""Measures the energy of a block of work from cumulative hardware counters:
the GPU's (NVML) and the CPU package's (Intel RAPL). A counter that cannot be
read gives None, as RAPL does until its energy_uj is made readable:
  sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj
"""

# System
import pathlib as pl
import time

RAPL = pl.Path("/sys/class/powercap/intel-rapl:0")
KEYS = ("train_seconds", "train_gpu_joules", "train_cpu_joules")


def counter_delta(start: int, end: int, wrap: int) -> int:
    """Increase of a counter that wraps to 0 after wrap."""
    return end - start if end >= start else end + wrap + 1 - start


class Rapl:
    """CPU package counter, in uJ, wrapping at max_energy_range_uj."""

    def __init__(self, root: pl.Path = RAPL):
        self.energy = root / "energy_uj"
        self.wrap = int((root / "max_energy_range_uj").read_text())

    def read(self) -> int:
        return int(self.energy.read_text())

    def joules(self, start: int, end: int) -> float:
        return counter_delta(start, end, self.wrap) / 1e6


class Nvml:
    """GPU counter since driver load, in mJ."""

    def __init__(self, index: int = 0):
        import pynvml

        pynvml.nvmlInit()
        self.pynvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def read(self) -> int:
        return self.pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def joules(self, start: int, end: int) -> float:
        return (end - start) / 1e3


def open_counter(make):
    """The counter and its first reading, or (None, None) if unreadable."""
    try:
        counter = make()
        return counter, counter.read()
    except Exception:
        return None, None


class EnergyMeter:
    """Records the seconds and the GPU and CPU joules of a with block, as
    .metrics."""

    def __init__(self, gpu=Nvml, cpu=Rapl):
        self.makes = {"gpu": gpu, "cpu": cpu}

    def __enter__(self):
        self.counters = {k: open_counter(make) for k, make in self.makes.items()}
        self.clock = time.perf_counter()
        return self

    def __exit__(self, *_):
        seconds = time.perf_counter() - self.clock
        self.metrics = {"train_seconds": seconds}
        for name, (counter, start) in self.counters.items():
            joules = None if counter is None else counter.joules(start, counter.read())
            self.metrics[f"train_{name}_joules"] = joules
