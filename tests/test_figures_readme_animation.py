# Third Party
import numpy as np
import PIL.Image

# Internal
import experiments.figures.readme_animation as readme_animation


def test_methods_follow_the_order_they_appeared():
    assert [label for label, *_ in readme_animation.METHODS] == readme_animation.ORDER


def test_grid_puts_frame_t_above_the_warped_images_above_their_differences():
    frame, start = np.full((2, 2), 5.0), np.full((2, 2), 1.0)
    warped = [np.full((2, 2), 4.0), np.full((2, 2), 5.0)]

    found = readme_animation.grid(frame, start, warped)

    assert [[p[0, 0] for p in row] for row in found] == [
        [5, 5, 5],
        [1, 4, 5],
        [4, 1, 0],
    ]


def test_render_sizes_panels_by_their_pixel_aspect():
    panels = [[np.zeros((10, 20))] * 5] * 3

    fig = readme_animation.render(
        panels,
        [np.stack(np.mgrid[0:10, 0:20], -1) * 2.0] * 4,
        ("t = 0%", "t_0 - t_0"),
        [(1.0, "1 s"), (2.0, "2 s"), (3.0, "3 s"), (4.0, "4 s")],
        (0, 1),
        1.0,
        [np.array([0.0, 10.0])] * 2,
        aspect=2.0,
    )

    height = 3 * readme_animation.PANEL_WIDTH_IN * 10 * 2.0 / 20
    height += (
        readme_animation.HEADER_IN
        + 2 * readme_animation.GAP_IN
        + readme_animation.FOOTER_IN
    )
    assert np.allclose(
        fig.get_size_inches(),
        [readme_animation.LABEL_IN + 5 * readme_animation.PANEL_WIDTH_IN, height],
    )
    assert readme_animation.rgb(fig, readme_animation.DPI).shape[2] == 3


def test_bar_lengths_scale_to_the_longest_time():
    assert np.allclose(
        readme_animation.bar_lengths([41.0, 82.0, 164.0]), [0.25, 0.5, 1.0]
    )


def test_pairwise_time_is_the_pair_time_times_the_pairs():
    seconds, label = readme_animation.pairwise_time(38.82, 9)

    assert np.isclose(seconds, 349.38)
    assert label == "349 s (9 × 39 s)"


def test_grid_levels_are_the_multiples_of_the_spacing_in_range():
    values = np.array([[-3.0, np.nan], [12.0, 25.0]])

    assert readme_animation.grid_levels(values, 10).tolist() == [0, 10, 20]
    assert readme_animation.grid_levels(np.full(2, np.nan), 10).size == 0


def test_grid_spacing_fits_the_cells_across_the_width():
    sources = np.stack(np.mgrid[0:4, 0:20], -1) * 0.5
    sources[0, :3] = np.nan

    assert np.isclose(readme_animation.grid_spacing(sources, 5), 2.0)


def test_frame_labels_give_the_time_in_percent_of_the_cycle():
    labels = readme_animation.frame_labels(20)

    assert labels[8] == ("$t = 40\\%$", "$t_{40} - t_0$")


def test_write_webp_writes_a_looping_animation(tmp_path):
    frames = [np.full((4, 4, 3), k * 100, dtype=np.uint8) for k in range(3)]

    readme_animation.write_webp(frames, tmp_path / "clip.webp", 100)

    with PIL.Image.open(tmp_path / "clip.webp") as image:
        assert image.n_frames == 3


def test_grid_lines_stay_within_the_first_frame():
    sources = np.stack(np.mgrid[0:10, 0:20], -1) * 2.0

    lines = readme_animation.grid_lines(sources, 4)

    assert lines[0].tolist() == [0, 10] and lines[1].tolist() == [0, 10, 20, 30]
