from manim import *

from colors import (
    BG_COLOR,
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    ONEHOT_ONE,
    ONEHOT_ZERO,
)


def create_one_hot_row(index, num_classes=27, cell_size=0.18):
    """Create a row of small squares representing a one-hot vector.

    Returns (VGroup of cells, list of Square objects).
    """
    cells = []
    for i in range(num_classes):
        sq = Square(
            side_length=cell_size,
            fill_opacity=0.85 if i == index else 0.15,
            fill_color=ONEHOT_ONE if i == index else ONEHOT_ZERO,
            stroke_width=0.5,
            stroke_color=GREY_D,
        )
        cells.append(sq)
    row = VGroup(*cells).arrange(RIGHT, buff=0)
    return row, cells


def create_char_tile(ch, font_size=36, width=0.8, height=0.9):
    """Create a single character tile (rounded rect + label)."""
    sq = RoundedRectangle(
        corner_radius=0.1,
        width=width,
        height=height,
        fill_color=BG_COLOR,
        fill_opacity=1,
        stroke_color=GREY_B,
        stroke_width=2,
    )
    label = Text(ch, font_size=font_size, color=CHAR_COLOR)
    label.move_to(sq)
    return VGroup(sq, label)


def create_prob_bar_chart(probs_list, context_label, max_bars=10):
    """Create a BarChart from a list of (char, prob) tuples.

    Returns (BarChart, title Text).
    """
    chars = [p[0] for p in probs_list[:max_bars]]
    vals = [p[1] for p in probs_list[:max_bars]]
    chart = BarChart(
        values=vals,
        bar_names=chars,
        y_range=[0, max(vals) * 1.3, 0.05],
        x_length=8,
        y_length=3.0,
        bar_width=0.55,
        bar_colors=[HIGHLIGHT_COLOR],
        x_axis_config={"font_size": 22},
        y_axis_config={"font_size": 18},
    )
    title = Text(
        f"P(next | {context_label})",
        font_size=28,
        color=WHITE,
    )
    title.next_to(chart, UP, buff=0.3)
    return chart, title
