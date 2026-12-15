# Third Party
import numpy as np

# Internal
import experiments.common.popi_slice as popi_slice


def test_lungs_crop_adds_the_margin_in_mm():
    labels = np.zeros((20, 30))
    labels[5:10, 8:20] = 1
    size = np.array([2.0, 1.0, 3.0])
    (bottom, top), (left, right) = popi_slice.lungs_crop(labels, size)
    margin = popi_slice.MARGIN_MM
    assert (bottom, top) == (5 - margin / 2, 9 + margin / 2)
    assert (left, right) == (8 - margin / 3, 19 + margin / 3)
