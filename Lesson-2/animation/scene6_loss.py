import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
)
from data import (
    RANDOM_LOSS_E,
    RANDOM_P_E_GIVEN_START,
    TRAINED_LOSS_E,
    TRAINED_P_E_GIVEN_START,
)


class Scene6_Loss(Scene):
    """Measuring Mistakes (~35s)"""

    def construct(self):
        title = Text("Measuring Mistakes", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- Concrete example: P(e | ., .) ---
        example = Text(
            'Example: context (., .)  \u2192  target "e"',
            font_size=26,
            color=WHITE,
        )
        example.next_to(title, DOWN, buff=0.5)
        self.play(FadeIn(example), run_time=0.4)

        # Before training
        rand_prob = MathTex(
            r"\text{Before training: } P(e) = "
            + f"{RANDOM_P_E_GIVEN_START:.4f}",
            font_size=28,
            color=GREY_B,
        )
        rand_prob.next_to(example, DOWN, buff=0.4)
        self.play(FadeIn(rand_prob), run_time=0.4)

        # Loss equation with concrete values
        loss_eq = MathTex(
            r"\text{loss} = -\log(P(e))",
            font_size=30,
            color=LOSS_COLOR,
        )
        loss_eq.next_to(rand_prob, DOWN, buff=0.4)
        self.play(Write(loss_eq), run_time=0.6)
        self.wait(0.3)

        # Compute for random init
        rand_loss = MathTex(
            r"= -\log("
            + f"{RANDOM_P_E_GIVEN_START:.4f}"
            + r") = "
            + f"{RANDOM_LOSS_E:.2f}",
            font_size=28,
            color=LOSS_COLOR,
        )
        rand_loss.next_to(loss_eq, DOWN, buff=0.2)
        self.play(Write(rand_loss), run_time=0.6)

        bad_label = Text("High loss = bad prediction", font_size=22, color=RED_B)
        bad_label.next_to(rand_loss, DOWN, buff=0.25)
        self.play(FadeIn(bad_label), run_time=0.3)
        self.wait(0.8)

        # After training
        trained_prob = MathTex(
            r"\text{After training: } P(e) = "
            + f"{TRAINED_P_E_GIVEN_START:.4f}",
            font_size=28,
            color=HIGHLIGHT_COLOR,
        )
        trained_prob.next_to(bad_label, DOWN, buff=0.4)

        trained_loss = MathTex(
            r"= -\log("
            + f"{TRAINED_P_E_GIVEN_START:.4f}"
            + r") = "
            + f"{TRAINED_LOSS_E:.2f}",
            font_size=28,
            color=GREEN_B,
        )
        trained_loss.next_to(trained_prob, DOWN, buff=0.2)

        self.play(FadeIn(trained_prob), run_time=0.4)
        self.play(Write(trained_loss), run_time=0.6)

        good_label = Text("Lower loss = better prediction", font_size=22, color=GREEN_B)
        good_label.next_to(trained_loss, DOWN, buff=0.25)
        self.play(FadeIn(good_label), run_time=0.3)
        self.wait(1.0)

        # --- Summary callout ---
        summary = Text(
            "Loss tells us HOW WRONG the model is",
            font_size=30,
            color=LOSS_COLOR,
        )
        summary.to_edge(DOWN, buff=0.6)
        summary_box = SurroundingRectangle(
            summary, color=LOSS_COLOR, buff=0.15, stroke_width=2,
            fill_color=LOSS_COLOR, fill_opacity=0.08,
        )
        self.play(
            FadeIn(summary, shift=UP * 0.2),
            Create(summary_box),
            run_time=0.8,
        )
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
