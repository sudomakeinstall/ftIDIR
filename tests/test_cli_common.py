# Third Party
import pytest

# Internal
from ftidir.cli import common


def test_make_run_dir_uses_run_name(tmp_path):
    run_dir = common.make_run_dir(tmp_path / "out", "omega16")

    assert run_dir == tmp_path / "out" / "omega16"
    assert run_dir.is_dir()


def test_make_run_dir_defaults_to_timestamp(tmp_path):
    run_dir = common.make_run_dir(tmp_path)

    assert run_dir.parent == tmp_path
    assert run_dir.name[:8].isdigit()


def test_make_run_dir_refuses_existing_run(tmp_path):
    common.make_run_dir(tmp_path, "omega16")

    with pytest.raises(FileExistsError):
        common.make_run_dir(tmp_path, "omega16")
