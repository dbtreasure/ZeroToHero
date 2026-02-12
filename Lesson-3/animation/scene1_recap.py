import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    BG_COLOR,
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
)


class Scene1_Recap(Scene):
    """Recap: Where We Left Off (~20s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        title = Text("Where We Left Off", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Lesson 2 pipeline boxes
        stages = [
            "Characters",
            "One-Hot",
            "Concat",
            "x @ W",
            "Softmax",
            "P(next)",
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

        pipeline = VGroup(*boxes).arrange(RIGHT, buff=0.3)
        pipeline.move_to(UP * 0.3)

        if pipeline.width > 13:
            pipeline.scale(13 / pipeline.width)

        arrows = []
        for i in range(len(boxes) - 1):
            arr = Arrow(
                boxes[i].get_right(), boxes[i + 1].get_left(),
                color=GREY_B, stroke_width=2, buff=0.05,
                max_tip_length_to_length_ratio=0.3,
            )
            arrows.append(arr)

        # Animate pipeline left to right
        self.play(FadeIn(boxes[0], shift=RIGHT * 0.2), run_time=0.5)
        for i in range(len(arrows)):
            self.play(
                GrowArrow(arrows[i]),
                FadeIn(boxes[i + 1], shift=RIGHT * 0.2),
                run_time=0.4,
            )
        self.wait(0.5)

        # Stats line
        stats = Text(
            "2 chars context  |  1,458 params  |  loss = 2.44",
            font_size=24, color=WHITE,
        )
        stats.next_to(pipeline, DOWN, buff=0.5)
        self.play(FadeIn(stats), run_time=0.5)
        self.wait(0.5)

        # Limitation callout
        limitation = Text(
            "No hidden layers — just a linear lookup",
            font_size=24, color=LOSS_COLOR,
        )
        limitation.next_to(stats, DOWN, buff=0.3)
        self.play(FadeIn(limitation, shift=UP * 0.1), run_time=0.5)
        self.wait(0.8)

        # Transition question
        transition = Text(
            "What if we added a hidden layer...\nand learned a smarter input representation?",
            font_size=26, color=HIGHLIGHT_COLOR,
            line_spacing=1.3,
        )
        transition.next_to(limitation, DOWN, buff=0.5)
        self.play(FadeIn(transition, shift=UP * 0.2), run_time=0.8)
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
