import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import math

from manim import *

from colors import (
    BG_COLOR,
    HIGHLIGHT_COLOR,
    LESSON2_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
)
from data import (
    DEV_LOSS,
    LESSON2_LOSS,
    LOSS_CURVE,
    TEST_LOSS,
    TRAIN_LOSS,
)


class Scene6_Training(Scene):
    """Training: 200,000 Steps (~50s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        # Title
        title = Text("Training: 200,000 Steps", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Setup text
        setup = Text(
            "Minibatch: 32  |  LR: 0.1 (then 0.01 at step 100k)",
            font_size=22,
            color=GREY_B,
        )
        setup.next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(setup), run_time=0.5)
        self.wait(0.5)

        # Build loss curve axes
        iters = sorted(LOSS_CURVE.keys())
        losses = [LOSS_CURVE[k] for k in iters]
        y_min = min(losses) - 0.05
        y_max = max(losses) + 0.05

        axes = Axes(
            x_range=[0, 200000, 50000],
            y_range=[y_min, y_max, 0.2],
            x_length=10,
            y_length=4.0,
            axis_config={"font_size": 16, "color": GREY_B},
            x_axis_config={"numbers_to_include": [0, 50000, 100000, 150000, 200000]},
            y_axis_config={"numbers_to_include": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]},
            tips=False,
        )
        axes.move_to(DOWN * 0.3)

        x_label = Text("iterations", font_size=16, color=GREY_B)
        x_label.next_to(axes.x_axis, DOWN, buff=0.25)
        y_label = Text("log10(loss)", font_size=16, color=GREY_B)
        y_label.next_to(axes.y_axis, LEFT, buff=0.25).rotate(PI / 2)

        self.play(Create(axes), FadeIn(x_label), FadeIn(y_label), run_time=1.0)
        self.wait(0.3)

        # Lesson 2 comparison line
        lesson2_log = math.log10(LESSON2_LOSS)
        lesson2_line = DashedLine(
            axes.c2p(0, lesson2_log),
            axes.c2p(200000, lesson2_log),
            color=LESSON2_COLOR,
            stroke_width=1.5,
            dash_length=0.1,
        )
        lesson2_label = Text("Lesson 2: 2.44", font_size=18, color=LESSON2_COLOR)
        lesson2_label.next_to(lesson2_line.get_end(), UP, buff=0.08)
        lesson2_label.align_to(lesson2_line, RIGHT)

        self.play(Create(lesson2_line), FadeIn(lesson2_label), run_time=0.6)
        self.wait(0.3)

        # Build the loss curve as a graph
        coords = [(it, LOSS_CURVE[it]) for it in iters]
        line_graph = axes.plot_line_graph(
            x_values=[c[0] for c in coords],
            y_values=[c[1] for c in coords],
            line_color=LOSS_COLOR,
            stroke_width=2.5,
            add_vertex_dots=False,
        )

        # Tracking dot
        dot = Dot(color=LOSS_COLOR, radius=0.06)
        dot.move_to(axes.c2p(coords[0][0], coords[0][1]))

        self.play(FadeIn(dot), run_time=0.2)

        # Animate the curve being drawn with the dot tracking along it
        self.play(
            Create(line_graph, rate_func=linear),
            MoveAlongPath(dot, line_graph["line_graph"], rate_func=linear),
            run_time=5.0,
        )
        self.wait(0.3)

        # Vertical dashed line at 100k with LR label
        lr_line = DashedLine(
            axes.c2p(100000, y_min),
            axes.c2p(100000, y_max),
            color=HIGHLIGHT_COLOR,
            stroke_width=1.5,
            dash_length=0.08,
        )
        lr_label = Text("LR: 0.1 \u2192 0.01", font_size=18, color=HIGHLIGHT_COLOR)
        lr_label.next_to(lr_line, UP, buff=0.1)

        self.play(Create(lr_line), FadeIn(lr_label), run_time=0.5)
        self.wait(1.0)

        # Fade out the dot
        self.play(FadeOut(dot), run_time=0.3)

        # Final evaluation box
        eval_text = Text(
            f"Train: {TRAIN_LOSS:.4f}  |  Dev: {DEV_LOSS:.4f}  |  Test: {TEST_LOSS:.4f}",
            font_size=24,
            color=WHITE,
        )
        eval_box = SurroundingRectangle(
            eval_text,
            color=HIGHLIGHT_COLOR,
            fill_opacity=0.08,
            buff=0.2,
            corner_radius=0.1,
        )
        eval_group = VGroup(eval_box, eval_text)
        eval_group.next_to(axes, DOWN, buff=0.3)

        self.play(FadeIn(eval_group), run_time=0.6)
        self.wait(1.0)

        # Improvement text
        improvement = Text("~12% improvement", font_size=22, color=HIGHLIGHT_COLOR)
        improvement.next_to(lesson2_label, DOWN, buff=0.2)
        self.play(FadeIn(improvement), run_time=0.4)
        self.wait(1.0)

        # Fade out chart elements for insight
        self.play(
            FadeOut(axes),
            FadeOut(x_label),
            FadeOut(y_label),
            FadeOut(line_graph),
            FadeOut(lesson2_line),
            FadeOut(lesson2_label),
            FadeOut(lr_line),
            FadeOut(lr_label),
            FadeOut(improvement),
            FadeOut(eval_group),
            FadeOut(setup),
            run_time=0.6,
        )
        self.wait(0.3)

        # Key insight
        insight_text = Text(
            "The hidden layer lets the network learn\nnon-linear patterns",
            font_size=30,
            color=WHITE,
        )
        insight_text.move_to(ORIGIN)
        insight_box = SurroundingRectangle(
            insight_text,
            color=HIGHLIGHT_COLOR,
            fill_opacity=0.08,
            buff=0.3,
            corner_radius=0.12,
        )
        insight_group = VGroup(insight_box, insight_text)

        self.play(FadeIn(insight_group), run_time=0.8)
        self.play(Indicate(insight_group, color=HIGHLIGHT_COLOR), run_time=0.8)
        self.wait(2.0)

        # End
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
