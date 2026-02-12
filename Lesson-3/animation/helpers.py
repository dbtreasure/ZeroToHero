from manim import *

from colors import (
    BG_COLOR,
    CHAR_COLOR,
    EMBED_COLOR,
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


def create_embedding_lookup_table(C_matrix, num_rows=27, num_cols=10, cell_size=0.2):
    """Create a colored grid representing the embedding table C.

    C_matrix: list of lists (num_rows x num_cols) of float values.
    Returns (VGroup of all cells, list of row VGroups).
    """
    itos = {
        0: ".", 1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g",
        8: "h", 9: "i", 10: "j", 11: "k", 12: "l", 13: "m", 14: "n",
        15: "o", 16: "p", 17: "q", 18: "r", 19: "s", 20: "t", 21: "u",
        22: "v", 23: "w", 24: "x", 25: "y", 26: "z",
    }
    rows = []
    all_cells = VGroup()
    for r in range(num_rows):
        row_cells = VGroup()
        # Row label
        label = Text(itos[r], font_size=14, color=CHAR_COLOR)
        for c in range(num_cols):
            val = C_matrix[r][c]
            intensity = min(abs(val) / 2.0, 1.0)
            if val > 0:
                color = interpolate_color(BLACK, EMBED_COLOR, intensity)
            else:
                color = interpolate_color(BLACK, RED_B, intensity)
            sq = Square(
                side_length=cell_size,
                fill_color=color,
                fill_opacity=0.8,
                stroke_width=0.3,
                stroke_color=GREY_D,
            )
            row_cells.add(sq)
        row_cells.arrange(RIGHT, buff=0)
        label.next_to(row_cells, LEFT, buff=0.1)
        row_group = VGroup(label, row_cells)
        rows.append(row_group)
        all_cells.add(row_group)
    all_cells.arrange(DOWN, buff=0)
    return all_cells, rows


def create_tanh_curve(x_range=(-4, 4), y_range=(-1.5, 1.5)):
    """Create small Axes with tanh function plotted.

    Returns (Axes, graph).
    """
    import numpy as np

    axes = Axes(
        x_range=[x_range[0], x_range[1], 1],
        y_range=[y_range[0], y_range[1], 0.5],
        x_length=3.0,
        y_length=2.0,
        axis_config={"font_size": 16, "color": GREY_B},
        tips=False,
    )
    graph = axes.plot(lambda x: np.tanh(x), color=HIGHLIGHT_COLOR, stroke_width=2.5)
    return axes, graph
