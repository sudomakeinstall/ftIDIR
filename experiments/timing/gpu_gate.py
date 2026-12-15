"""Keeps heat out of timed runs: checks that the GPU graphics clock is locked
at LOCKED_MHZ (default 1200), as every reported time assumes, waits until the
GPU is cool before a run, and samples its graphics clock and slowdown reasons
during the run, to tell whether it was throttled.

Usage (experiments/timing/run_locked.sh):
  uv run python -m experiments.timing.gpu_gate check
    (exit code 1 unless the clock is locked)
  uv run python -m experiments.timing.gpu_gate wait
  uv run python -m experiments.timing.gpu_gate run <samples.csv> -- <command ...>
    (exit code 3 if the run was throttled, else the command's)
"""

# System
import os
import pathlib as pl
import subprocess
import sys
import time

QUERY = [
    "clocks.sm",
    "temperature.gpu",
    "clocks_throttle_reasons.sw_thermal_slowdown",
    "clocks_throttle_reasons.hw_thermal_slowdown",
    "clocks_throttle_reasons.hw_slowdown",
    "power.draw",
]
SLOWDOWNS = slice(2, 5)
POWER = QUERY.index("power.draw")
THROTTLED = 3


def expected_mhz() -> int:
    return int(os.environ.get("LOCKED_MHZ", "1200"))


def start_celsius() -> int:
    return int(os.environ.get("START_CELSIUS", "80"))


def query(field: str) -> int:
    found = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(found.stdout.split()[0])


def require_locked_clock():
    """Stops unless the graphics clock is at LOCKED_MHZ."""
    clock = query("clocks.sm")
    if clock != expected_mhz():
        raise SystemExit(
            f"GPU clock {clock} MHz, expected {expected_mhz()}; run: "
            f"LOCKED_MHZ={expected_mhz()} experiments/timing/lock_gpu_clock.sh"
        )


def wait_cool(poll_seconds: float = 10.0) -> int:
    """Waits until the GPU is below START_CELSIUS; returns its temperature."""
    while (found := query("temperature.gpu")) >= start_celsius():
        time.sleep(poll_seconds)
    return found


def throttled(fields: list[str], expected: int) -> bool:
    """Whether a sample (fields of QUERY) is below the locked clock or has a
    slowdown."""
    return int(fields[0]) < expected or "Active" in fields[SLOWDOWNS]


def throttled_samples(text: str, expected: int) -> int:
    """Samples (CSV rows of QUERY, or of its first five fields as sampled
    before power was) below the locked clock or with a slowdown."""
    count = 0
    for line in text.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < SLOWDOWNS.stop or not fields[0].isdigit():
            continue
        count += throttled(fields, expected)
    return count


class Sampler:
    """Samples QUERY every second into a file while in use."""

    def __init__(self, path: pl.Path):
        self.path = path

    def __enter__(self):
        self.file = self.path.open("w")
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(QUERY)}",
                "--format=csv,noheader,nounits",
                "-lms",
                "1000",
            ],
            stdout=self.file,
        )
        return self

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()
        self.file.close()

    def throttled(self) -> int:
        return throttled_samples(self.path.read_text(), expected_mhz())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["check"]:
        require_locked_clock()
        print(f"GPU clock locked at {expected_mhz()} MHz", flush=True)
        return 0
    if argv == ["wait"]:
        print(f"GPU at {wait_cool()} C", flush=True)
        return 0
    if len(argv) >= 4 and argv[0] == "run" and argv[2] == "--":
        with Sampler(pl.Path(argv[1])) as sampler:
            code = subprocess.run(argv[3:]).returncode
        count = sampler.throttled()
        if count:
            print(f"THROTTLED: {count} samples in {argv[1]}", flush=True)
        return code or (THROTTLED if count else 0)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
