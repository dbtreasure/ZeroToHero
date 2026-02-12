import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    BG_COLOR,
    EMBED_COLOR,
    HIDDEN_COLOR,
    HIGHLIGHT_COLOR,
    LESSON2_COLOR,
    TITLE_COLOR,
)


class Scene9_BigPicture(Scene):
    """The Big Picture (~30s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        title = Text("The Big Picture", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Full pipeline: stages with special colors for embed and hidden
        stage_defs = [
            ("Characters", HIGHLIGHT_COLOR, BLUE_E),
            ("C Lookup", EMBED_COLOR, BLUE_E),
            ("Concat", HIGHLIGHT_COLOR, BLUE_E),
            ("Hidden(tanh)", HIDDEN_COLOR, BLUE_E),
            ("Softmax", HIGHLIGHT_COLOR, BLUE_E),
            ("P(next)", HIGHLIGHT_COLOR, BLUE_E),
            ("Sample", HIGHLIGHT_COLOR, BLUE_E),
        ]

        boxes = []
        for stage_name, stroke_col, fill_col in stage_defs:
            box = RoundedRectangle(
                corner_radius=0.15, width=1.55, height=0.7,
                fill_color=fill_col, fill_opacity=0.3,
                stroke_color=stroke_col, stroke_width=2,
            )
            label = Text(stage_name, font_size=19, color=WHITE)
            label.move_to(box)
            boxes.append(VGroup(box, label))

        pipeline = VGroup(*boxes).arrange(RIGHT, buff=0.25)
        pipeline.next_to(title, DOWN, buff=0.5)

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

        # Animate pipeline
        self.play(FadeIn(boxes[0], shift=RIGHT * 0.2), run_time=0.4)
        for i in range(len(arrows)):
            self.play(
                GrowArrow(arrows[i]),
                FadeIn(boxes[i + 1], shift=RIGHT * 0.2),
                run_time=0.35,
            )
        self.wait(0.5)

        # Summary comparison: Lesson 2 vs Lesson 3
        compare_title = Text("Comparison", font_size=28, color=WHITE)
        compare_title.next_to(pipeline, DOWN, buff=0.6)

        l2_label = Text("Lesson 2:", font_size=22, color=LESSON2_COLOR)
        l2_stats = Text(
            "2-char context  |  1,458 params  |  loss 2.44",
            font_size=22, color=LESSON2_COLOR,
        )
        l3_label = Text("Lesson 3:", font_size=22, color=HIGHLIGHT_COLOR)
        l3_stats = Text(
            "3-char context  |  11,897 params  |  loss 2.12",
            font_size=22, color=HIGHLIGHT_COLOR,
        )

        l2_row = VGroup(l2_label, l2_stats).arrange(RIGHT, buff=0.3)
        l3_row = VGroup(l3_label, l3_stats).arrange(RIGHT, buff=0.3)
        comparison = VGroup(l2_row, l3_row).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        comparison.next_to(compare_title, DOWN, buff=0.3)

        self.play(FadeIn(compare_title), run_time=0.4)
        self.play(FadeIn(l2_row, shift=RIGHT * 0.1), run_time=0.5)
        self.play(FadeIn(l3_row, shift=RIGHT * 0.1), run_time=0.5)
        self.wait(0.8)

        # What we gained
        gain1 = Text(
            "  Embeddings replaced one-hot",
            font_size=22, color=WHITE,
        )
        gain2 = Text(
            "  Hidden layer adds non-linearity",
            font_size=22, color=WHITE,
        )
        gains = VGroup(gain1, gain2).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        gains.next_to(comparison, DOWN, buff=0.4)

        self.play(
            LaggedStart(
                FadeIn(gain1, shift=RIGHT * 0.1),
                FadeIn(gain2, shift=RIGHT * 0.1),
                lag_ratio=0.3,
            ),
            run_time=0.8,
        )
        self.wait(0.8)

        # Teaser
        teaser = Text(
            "Next: What happens with even more layers?\nBackpropagation in detail...",
            font_size=24, color=HIGHLIGHT_COLOR,
            line_spacing=1.3,
        )
        teaser.next_to(gains, DOWN, buff=0.4)
        self.play(FadeIn(teaser, shift=UP * 0.2), run_time=0.8)
        self.wait(2.5)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
