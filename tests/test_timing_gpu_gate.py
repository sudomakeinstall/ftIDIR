# Third Party
import pytest

# Internal
import experiments.timing.gpu_gate as gpu_gate


def test_counts_samples_below_the_clock_or_slowed():
    text = "\n".join(
        [
            "1200, 75, Not Active, Not Active, Not Active, 178.88",
            "1140, 89, Active, Not Active, Not Active, 240.10",
            "1200, 89, Not Active, Active, Not Active",
            "1200, 89, Not Active, Not Active, Not Active",
        ]
    )
    assert gpu_gate.throttled_samples(text, 1200) == 2


def test_ignores_malformed_lines():
    assert gpu_gate.throttled_samples("\n[N/A], 80\n", 1200) == 0


@pytest.mark.parametrize("argv", [[], ["run", "x.csv"], ["--help"]])
def test_unknown_arguments_run_nothing(argv):
    with pytest.raises(SystemExit):
        gpu_gate.main(argv)
