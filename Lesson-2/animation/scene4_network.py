import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *
from manim_ml.neural_network import NeuralNetwork, FeedForwardLayer

from colors import (
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
    WEIGHT_NEG,
    WEIGHT_POS,
)
from training_snapshots import WEIGHT_SNAPSHOTS


class Scene4_Network(Scene):
    """Meet the Network (~55s)"""

    def construct(self):
        title = Text("Meet the Network", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- ManimML neural network diagram ---
        nn = NeuralNetwork([
            FeedForwardLayer(num_nodes=6),
            FeedForwardLayer(num_nodes=4),
        ])
        nn.scale(0.7)
        nn.next_to(title, DOWN, buff=0.5)

        input_label = Text("input (54)", font_size=22, color=GREY_B)
        output_label = Text("output (27)", font_size=22, color=GREY_B)
        input_label.next_to(nn, LEFT, buff=0.3).shift(DOWN * 0.1)
        output_label.next_to(nn, RIGHT, buff=0.3).shift(DOWN * 0.1)

        w_conn_label = MathTex(r"\mathbf{W}", font_size=30, color=WEIGHT_POS)
        w_conn_label.next_to(nn, UP, buff=0.15)

        self.play(FadeIn(nn), run_time=0.6)
        self.play(
            FadeIn(input_label),
            FadeIn(output_label),
            FadeIn(w_conn_label),
            run_time=0.5,
        )

        # Forward pass animation
        fwd = nn.make_forward_pass_animation()
        self.play(fwd, run_time=2.0)
        self.wait(0.5)

        # --- Transition: zoom into W as heatmap ---
        self.play(
            FadeOut(nn), FadeOut(input_label), FadeOut(output_label), FadeOut(w_conn_label),
            run_time=0.5,
        )

        # Weight matrix heatmap (18x9 subset of real trained weights)
        w_trained = WEIGHT_SNAPSHOTS[199]
        pixel_rows = 18
        pixel_cols = 9
        pixel_size = min(3.5 / pixel_cols, 3.0 / pixel_rows)

        pixels = VGroup()
        for r in range(pixel_rows):
            for c in range(pixel_cols):
                val = w_trained[r][c]
                # Map value to color: positive = blue, negative = red
                intensity = min(abs(val) / 4.0, 1.0)
                if val > 0:
                    color = interpolate_color(WHITE, WEIGHT_POS, intensity)
                else:
                    color = interpolate_color(WHITE, WEIGHT_NEG, intensity)
                sq = Square(
                    side_length=pixel_size,
                    fill_color=color,
                    fill_opacity=0.8,
                    stroke_width=0.3,
                    stroke_color=GREY_D,
                )
                pixels.add(sq)
        pixels.arrange_in_grid(rows=pixel_rows, cols=pixel_cols, buff=0)

        w_rect = SurroundingRectangle(
            pixels, color=WEIGHT_POS, buff=0.08, stroke_width=2,
        )
        w_label = MathTex(r"\mathbf{W}", font_size=36, color=WHITE)
        w_label.next_to(w_rect, UP, buff=0.15)
        w_dims = Text("54 rows x 27 cols", font_size=18, color=GREY_B)
        w_dims.next_to(w_rect, DOWN, buff=0.15)

        heatmap_group = VGroup(pixels, w_rect, w_label, w_dims)
        heatmap_group.move_to(ORIGIN + DOWN * 0.3)

        self.play(FadeIn(heatmap_group), run_time=0.8)
        self.wait(0.5)

        # Reveal: "The entire model is 1,458 numbers"
        reveal = Text(
            "The entire model is 1,458 numbers (54 x 27)",
            font_size=28,
            color=WHITE,
        )
        reveal.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(reveal, shift=UP * 0.2), run_time=0.6)
        self.wait(1.0)
        self.play(FadeOut(reveal), run_time=0.3)

        # --- Equation: logits = x . W with dimensions ---
        eq = MathTex(
            r"\text{logits}",
            r"=",
            r"\mathbf{x}",
            r"\cdot",
            r"\mathbf{W}",
            font_size=34,
        )
        dims = MathTex(
            r"(1 \times 54)",
            r"\cdot",
            r"(54 \times 27)",
            r"=",
            r"(1 \times 27)",
            font_size=24,
            color=GREY_B,
        )
        eq_group = VGroup(eq, dims).arrange(DOWN, buff=0.15)
        eq_group.to_edge(DOWN, buff=0.5)

        self.play(Write(eq), run_time=0.6)
        self.play(FadeIn(dims), run_time=0.4)
        self.wait(0.8)

        # --- Highlight rows: one-hot selects rows ---
        highlight0 = SurroundingRectangle(
            VGroup(*pixels[0:pixel_cols]),
            color=CHAR_COLOR, buff=0.02, stroke_width=2.5,
        )
        highlight5 = SurroundingRectangle(
            VGroup(*pixels[pixel_cols * 5 : pixel_cols * 6]),
            color=CHAR_COLOR, buff=0.02, stroke_width=2.5,
        )
        h0_label = Text('row 0  "."', font_size=16, color=CHAR_COLOR)
        h5_label = Text('row 5  "e"', font_size=16, color=CHAR_COLOR)
        h0_label.next_to(highlight0, RIGHT, buff=0.15)
        h5_label.next_to(highlight5, RIGHT, buff=0.15)

        self.play(Create(highlight0), FadeIn(h0_label), run_time=0.5)
        self.play(Create(highlight5), FadeIn(h5_label), run_time=0.5)
        self.wait(0.5)

        # Key insight box
        self.play(FadeOut(eq_group), run_time=0.3)

        insight = Text(
            'One-hot input \u2192 just selects 2 rows from W',
            font_size=30,
            color=HIGHLIGHT_COLOR,
        )
        insight.to_edge(DOWN, buff=0.7)
        insight_box = SurroundingRectangle(
            insight, color=HIGHLIGHT_COLOR, buff=0.15, stroke_width=2,
            fill_color=HIGHLIGHT_COLOR, fill_opacity=0.08,
        )
        self.play(
            FadeIn(insight, shift=UP * 0.2),
            Create(insight_box),
            run_time=0.8,
        )
        self.play(
            Indicate(insight, color=WHITE, scale_factor=1.05),
            run_time=0.6,
        )
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
