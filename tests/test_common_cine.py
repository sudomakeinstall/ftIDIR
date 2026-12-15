# Third Party
import numpy as np
import torch as t

# Internal
import experiments.common.cine as cine


def test_box_union_spans_every_box():
    boxes = [
        (np.arange(-5, 5, 0.5), np.arange(0, 3, 0.5)),
        (np.arange(-2, 8, 0.5), np.arange(-4, 1, 0.5)),
    ]

    rows, cols = cine.box_union(boxes)

    assert rows[0] == -5 and rows[-1] == 7.5
    assert cols[0] == -4 and cols[-1] == 2.5


def test_crop_boxes_the_inside_pixels_with_a_margin():
    offsets = np.arange(-5, 5, cine.PIXEL_MM)
    inside = np.zeros((len(offsets), len(offsets)), dtype=bool)
    inside[4:6, 10:13] = True

    rows, cols = cine.crop(inside, offsets, 1.0)

    assert rows[0] == offsets[4] - 1 and rows[-1] < offsets[5] + 1
    assert cols[0] == offsets[10] - 1 and cols[-1] < offsets[12] + 1


def test_square_widens_the_shorter_side_about_its_middle():
    step = cine.PIXEL_MM
    rows, cols = cine.square(np.arange(4) * step, np.arange(10) * step)

    assert len(rows) == len(cols) == 10
    assert rows[0] == -3 * step and np.allclose(np.diff(rows), step)
    assert np.array_equal(cols, np.arange(10) * step)


def test_in_volume_excludes_points_past_any_edge():
    coords = t.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [0, 1.01, 0]])

    assert cine.in_volume(coords).tolist() == [True, True, False]
