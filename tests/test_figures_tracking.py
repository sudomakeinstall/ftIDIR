# Third Party
import numpy as np

# Internal
import experiments.common.paper_style as paper_style
import experiments.figures.tracking as tracking_figure


def test_figure_stacks_one_row_per_dataset_titled_once_at_the_text_width():
    sources = [np.stack(np.mgrid[0:10, 0:20], -1) * 2.0] * 4
    rows = [
        (
            [np.zeros((10, 20))] * 6,
            sources,
            "A",
            (0, 1),
            [np.array([0.0, 10.0])] * 2,
            1.0,
        ),
        (
            [np.zeros((20, 20))] * 6,
            sources,
            "B",
            (0, 1),
            [np.array([0.0, 10.0])] * 2,
            0.5,
        ),
    ]

    fig = tracking_figure.figure(rows)

    assert np.isclose(fig.get_size_inches()[0], paper_style.TEXT_WIDTH_IN)
    assert len(fig.axes) == 2 * 6
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles[:2] == ["Moving", "Fixed"] and len(titles) == 6


def test_row_puts_moving_and_fixed_before_the_warped_images():
    sources = [np.stack(np.mgrid[0:10, 0:20], -1) * 2.0] * 2
    moving, fixed = np.zeros((10, 20)), np.ones((10, 20))
    warped = [np.full((10, 20), 2.0), np.full((10, 20), 3.0)]
    grid = [[fixed] * 3, [moving, *warped], [fixed - moving] * 3]
    found = [(None, sources), (grid, sources)]

    panels, *_ = tracking_figure.row(found, "A", (0, 1), 1.0)

    assert [p[0, 0] for p in panels] == [0.0, 1.0, 2.0, 3.0]


def test_row_label_names_the_dataset_and_registration():
    assert tracking_figure.row_label_text("CCTA", "ED", "ES") == (
        "CCTA\n$\\mathrm{ED} \\to \\mathrm{ES}$"
    )
