import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
)


class Scene10_BigPicture(Scene):
    """The Big Picture (~40s)"""

    def construct(self):
        title = Text("The Big Picture", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Pipeline boxes with larger font
        stages = [
            "Characters",
            "One-Hot",
            "Concatenate",
            "x @ W",
            "Softmax",
            "Probabilities",
            "Sample",
        ]

        boxes = []
        for stage in stages:
            box = RoundedRectangle(
                corner_radius=0.15, width=1.6, height=0.7,
                fill_color=BLUE_E, fill_opacity=0.3,
                stroke_color=HIGHLIGHT_COLOR, stroke_width=2,
            )
            label = Text(stage, font_size=22, color=WHITE)
            label.move_to(box)
            boxes.append(VGroup(box, label))

        # Arrange in a row
        pipeline = VGroup(*boxes).arrange(RIGHT, buff=0.3)
        pipeline.move_to(UP * 0.3)

        # Scale to fit if needed
        if pipeline.width > 13:
            pipeline.scale(13 / pipeline.width)

        # Arrows between boxes
        arrows = []
        for i in range(len(boxes) - 1):
            arr = Arrow(
                boxes[i].get_right(), boxes[i + 1].get_left(),
                color=GREY_B, stroke_width=2, buff=0.05,
                max_tip_length_to_length_ratio=0.3,
            )
            arrows.append(arr)

        # Animate: build left to right at 0.5s per box
        self.play(FadeIn(boxes[0], shift=RIGHT * 0.2), run_time=0.5)
        for i in range(len(arrows)):
            self.play(
                GrowArrow(arrows[i]),
                FadeIn(boxes[i + 1], shift=RIGHT * 0.2),
                run_time=0.5,
            )
        self.wait(1.0)

        # --- Limitations with scene references ---
        limits_title = Text("Limitations", font_size=30, color=LOSS_COLOR)
        limits_title.next_to(pipeline, DOWN, buff=0.6)
        self.play(FadeIn(limits_title), run_time=0.3)

        lim1 = Text(
            "\u2022 Only 2 characters of context (remember Scene 1\u2019s window)",
            font_size=24, color=WHITE,
        )
        lim2 = Text(
            "\u2022 1,458 parameters (the weight matrix from Scene 4)",
            font_size=24, color=WHITE,
        )
        lim3 = Text(
            "\u2022 No hidden layers \u2014 linear model",
            font_size=24, color=WHITE,
        )
        limits = VGroup(lim1, lim2, lim3).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        limits.next_to(limits_title, DOWN, buff=0.3)

        self.play(
            LaggedStart(*[FadeIn(l, shift=RIGHT * 0.1) for l in [lim1, lim2, lim3]], lag_ratio=0.2),
            run_time=1.0,
        )
        self.wait(1.0)

        # --- Teaser ---
        teaser = Text(
            "Next: Embeddings, hidden layers, deeper networks",
            font_size=26, color=HIGHLIGHT_COLOR,
        )
        teaser.next_to(limits, DOWN, buff=0.5)
        self.play(FadeIn(teaser, shift=UP * 0.2), run_time=0.8)
        self.wait(2.5)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=1.0)
