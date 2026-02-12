import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
    WEIGHT_NEG,
    WEIGHT_POS,
)
from data import ITOS
from training_snapshots import WEIGHT_SNAPSHOTS


class Scene8_WeightsEvolve(Scene):
    """Weights Come Alive: heatmap evolution through training (~40s)"""

    def construct(self):
        title = Text("Weights Come Alive", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Show a subset of the weight matrix for rendering performance.
        # Use first 18 rows x first 9 columns = 162 rectangles.
        # Rows correspond to input features (pairs of char indices packed into 54 rows),
        # columns to output character predictions.
        num_rows = 18
        num_cols = 9
        cell_w = 0.38
        cell_h = 0.28

        # Compute global max absolute weight across all snapshots for consistent coloring
        global_max = 0.0
        snapshot_iters = sorted(WEIGHT_SNAPSHOTS.keys())
        for it in snapshot_iters:
            mat = WEIGHT_SNAPSHOTS[it]
            for r in range(num_rows):
                for c in range(num_cols):
                    val = abs(mat[r][c])
                    if val > global_max:
                        global_max = val

        if global_max == 0:
            global_max = 1.0

        def weight_to_color(val):
            """Map a weight value to a color: positive -> BLUE_B, negative -> RED_B, zero -> WHITE."""
            intensity = min(abs(val) / global_max, 1.0)
            if val >= 0:
                return interpolate_color(WHITE, WEIGHT_POS, intensity)
            else:
                return interpolate_color(WHITE, WEIGHT_NEG, intensity)

        # Build initial heatmap from iteration 0
        init_mat = WEIGHT_SNAPSHOTS[0]
        rects = []
        for r in range(num_rows):
            row_rects = []
            for c in range(num_cols):
                val = init_mat[r][c]
                rect = Rectangle(
                    width=cell_w,
                    height=cell_h,
                    fill_color=weight_to_color(val),
                    fill_opacity=0.9,
                    stroke_width=0.3,
                    stroke_color=GREY_D,
                )
                row_rects.append(rect)
            rects.append(row_rects)

        # Arrange into a grid
        grid = VGroup()
        for r in range(num_rows):
            row_group = VGroup(*rects[r]).arrange(RIGHT, buff=0)
            grid.add(row_group)
        grid.arrange(DOWN, buff=0)
        grid.next_to(title, DOWN, buff=0.4)
        grid.scale_to_fit_height(4.2)

        # Column labels (output chars) along the top
        col_labels = VGroup()
        first_row = grid[0]
        for c in range(num_cols):
            ch = ITOS.get(c, "?")
            label = Text(ch, font_size=14, color=GREY_B)
            label.next_to(first_row[c], UP, buff=0.06)
            col_labels.add(label)

        # Row labels (input feature index) along the left
        row_labels = VGroup()
        for r in range(num_rows):
            label = Text(str(r), font_size=12, color=GREY_D)
            label.next_to(grid[r][0], LEFT, buff=0.08)
            row_labels.add(label)

        # Axis labels
        col_axis_label = Text("output char", font_size=16, color=GREY_B)
        col_axis_label.next_to(col_labels, UP, buff=0.12)
        row_axis_label = Text("input feature", font_size=16, color=GREY_B)
        row_axis_label.next_to(row_labels, LEFT, buff=0.12)
        row_axis_label.rotate(PI / 2)

        # Iteration label
        iter_label = Text("iteration 0  (random init)", font_size=22, color=LOSS_COLOR)
        iter_label.to_edge(DOWN, buff=0.5)

        self.play(
            FadeIn(grid),
            FadeIn(col_labels),
            FadeIn(row_labels),
            FadeIn(col_axis_label),
            FadeIn(row_axis_label),
            FadeIn(iter_label),
            run_time=1.0,
        )
        self.wait(1.0)

        # Animate through each training snapshot
        for snap_i, it in enumerate(snapshot_iters[1:], start=1):
            mat = WEIGHT_SNAPSHOTS[it]

            # Build list of color-change animations
            anims = []
            for r in range(num_rows):
                for c in range(num_cols):
                    val = mat[r][c]
                    new_color = weight_to_color(val)
                    anims.append(
                        rects[r][c].animate.set_fill(color=new_color)
                    )

            # Iteration label update
            if it == snapshot_iters[-1]:
                label_text = f"iteration {it}  (final)"
            else:
                label_text = f"iteration {it}"
            new_iter_label = Text(label_text, font_size=21, color=LOSS_COLOR)
            new_iter_label.to_edge(DOWN, buff=0.5)

            anims.append(FadeOut(iter_label))
            anims.append(FadeIn(new_iter_label))

            # Faster for early iterations, slower for later ones
            rt = 0.6 if snap_i <= 4 else 0.8
            self.play(*anims, run_time=rt)
            iter_label = new_iter_label

            # Extra pause on final snapshot
            if it == snapshot_iters[-1]:
                self.wait(1.0)
            else:
                self.wait(0.3)

        # Insight annotation
        insight = Text(
            'The network discovered that "a" is the most common start',
            font_size=20,
            color=HIGHLIGHT_COLOR,
        )
        insight.next_to(iter_label, UP, buff=0.25)
        self.play(FadeIn(insight, shift=UP * 0.15), run_time=0.6)
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
