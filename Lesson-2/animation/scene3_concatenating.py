import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    ONEHOT_ONE,
    TITLE_COLOR,
)
from helpers import create_one_hot_row


class Scene3_ConcatenatingInputs(Scene):
    """Concatenating Inputs (~50s)"""

    def construct(self):
        title = Text("Concatenating Inputs", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Context: for trigram (., e) -> m
        context_label = Text(
            'Example input: (., e)',
            font_size=26, color=GREY_B,
        )
        context_label.next_to(title, DOWN, buff=0.4)
        self.play(FadeIn(context_label), run_time=0.4)

        # Two one-hot vectors, initially separated
        cell_size = 0.19
        onehot_dot, cells_dot = create_one_hot_row(0, cell_size=cell_size)  # '.' = index 0
        onehot_e, cells_e = create_one_hot_row(5, cell_size=cell_size)      # 'e' = index 5

        # Labels
        dot_label = Text('"."', font_size=22, color=CHAR_COLOR)
        e_label = Text('"e"', font_size=22, color=CHAR_COLOR)

        # Position: side by side with gap
        onehot_dot.move_to(LEFT * 3.0 + UP * 0.3)
        onehot_e.move_to(RIGHT * 3.0 + UP * 0.3)

        dot_label.next_to(onehot_dot, UP, buff=0.2)
        e_label.next_to(onehot_e, UP, buff=0.2)

        self.play(
            FadeIn(dot_label), FadeIn(e_label),
            LaggedStart(*[FadeIn(c) for c in cells_dot], lag_ratio=0.02),
            LaggedStart(*[FadeIn(c) for c in cells_e], lag_ratio=0.02),
            run_time=1.2,
        )
        self.wait(0.5)

        # --- Animate concatenation: slide second vector next to first ---
        # Target: both form a 54-cell row centered
        total_width = 54 * cell_size
        target_left_x = -total_width / 2

        target_pos_dot = LEFT * (total_width / 2 - 27 * cell_size / 2) + UP * 0.3
        target_pos_e = target_pos_dot + RIGHT * 27 * cell_size

        concat_label = Text("concatenate", font_size=24, color=HIGHLIGHT_COLOR)
        concat_label.move_to(UP * 0.3)

        self.play(FadeIn(concat_label), run_time=0.4)
        self.wait(0.3)

        self.play(
            onehot_dot.animate.move_to(target_pos_dot),
            onehot_e.animate.move_to(target_pos_e),
            dot_label.animate.next_to(target_pos_dot + UP * (cell_size / 2), UP, buff=0.2),
            e_label.animate.next_to(target_pos_e + UP * (cell_size / 2), UP, buff=0.2),
            FadeOut(concat_label),
            run_time=1.0,
        )
        self.wait(0.3)

        # Dashed boundary line at position 27
        combined = VGroup(onehot_dot, onehot_e)
        boundary_x = onehot_dot.get_right()[0]
        boundary = DashedLine(
            start=UP * 0.6 + RIGHT * boundary_x,
            end=DOWN * 0.1 + RIGHT * boundary_x,
            color=GREY_B, stroke_width=2.5, dash_length=0.08,
        )
        self.play(Create(boundary), run_time=0.4)

        # Brace below
        brace = Brace(combined, DOWN, color=GREY_B)
        brace_label = Text("54 values", font_size=22, color=WHITE)
        brace_label.next_to(brace, DOWN, buff=0.15)
        self.play(GrowFromCenter(brace), FadeIn(brace_label), run_time=0.6)
        self.wait(0.5)

        # Pulse the two non-zero cells to draw attention
        self.play(
            Indicate(cells_dot[0], color=ONEHOT_ONE, scale_factor=1.8),
            Indicate(cells_e[5], color=ONEHOT_ONE, scale_factor=1.8),
            run_time=0.8,
        )
        self.wait(0.3)

        # Note
        note = Text(
            "Only 2 of 54 values are non-zero",
            font_size=26, color=HIGHLIGHT_COLOR,
        )
        note.next_to(brace_label, DOWN, buff=0.4)
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.6)
        self.wait(1.5)

        # Equation
        equation = MathTex(
            r"\mathbf{x} = [\text{one\_hot}(c_1) \;\; ; \;\; \text{one\_hot}(c_2)]",
            font_size=34, color=WHITE,
        )
        equation.next_to(note, DOWN, buff=0.5)
        self.play(Write(equation), run_time=1.0)
        self.wait(1.5)

        # Fade to question ending
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
        self.wait(0.3)

        ending_question = Text(
            "We have a 54-dimensional input vector. Now what?",
            font_size=34, color=HIGHLIGHT_COLOR,
        )
        ending_question.move_to(ORIGIN)
        self.play(FadeIn(ending_question, shift=UP * 0.2), run_time=0.8)
        self.wait(2.0)
        self.play(FadeOut(ending_question), run_time=0.8)
