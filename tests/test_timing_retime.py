# System
import pathlib as pl

# Internal
import experiments.timing.retime as retime


def test_retimed_dir_mirrors_the_study():
    found = retime.retimed_dir(
        pl.Path("/s/popi/case1/ftidir"), pl.Path("/s"), pl.Path("/r")
    )
    assert found == pl.Path("/r/popi/case1/ftidir")
