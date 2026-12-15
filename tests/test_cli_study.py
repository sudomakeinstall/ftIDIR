# Third Party
import numpy as np

# Internal
from ftidir import config, io
from ftidir.cli import study


def test_paired_frames_limit_the_evaluated_pairs(tmp_path):
    image = tmp_path / "4d.nii.gz"
    io.write_image(
        io.Image(np.zeros((10, 2, 2, 2)), np.ones(4), np.zeros(4), np.eye(4)), image
    )
    subject = config.StudySubject(
        name="case", reference_frames=[0], paired_frames=[1, 2, 3, 4, 5]
    )

    assert study.eval_pairs(subject, image) == [(0, f) for f in range(1, 6)]
    assert (
        len(study.eval_pairs(subject.model_copy(update={"paired_frames": None}), image))
        == 9
    )
