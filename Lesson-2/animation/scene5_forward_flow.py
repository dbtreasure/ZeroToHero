import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *
from manim_ml.neural_network import NeuralNetwork, FeedForwardLayer

from colors import (
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
)
from data import (
    RANDOM_INIT_PROBS,
    TRAINED_PROBS,
)


class Scene5_ForwardFlow(Scene):
    """Data Flows Through (~65s)"""

    def construct(self):
        title = Text("Data Flows Through", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- ManimML forward pass animation ---
        nn = NeuralNetwork([
            FeedForwardLayer(num_nodes=6),
            FeedForwardLayer(num_nodes=4),
        ])
        nn.scale(0.8)
        nn.next_to(title, DOWN, buff=0.6)

        input_label = Text("x (one-hot)", font_size=20, color=GREY_B)
        output_label = Text("logits", font_size=20, color=GREY_B)
        input_label.next_to(nn, LEFT, buff=0.3)
        output_label.next_to(nn, RIGHT, buff=0.3)

        self.play(FadeIn(nn), FadeIn(input_label), FadeIn(output_label), run_time=0.5)

        # Play the forward pass
        fwd = nn.make_forward_pass_animation()
        self.play(fwd, run_time=2.5)
        self.wait(0.3)

        # --- Transition to softmax equation ---
        self.play(
            FadeOut(nn), FadeOut(input_label),
            output_label.animate.move_to(ORIGIN + UP * 1.5),
            run_time=0.5,
        )

        soft_title = Text("Softmax: Logits \u2192 Probabilities", font_size=34, color=TITLE_COLOR)
        soft_title.next_to(title, DOWN, buff=0.4)

        soft_eq = MathTex(
            r"P(c) = \frac{e^{\text{logit}_c}}{\sum_j e^{\text{logit}_j}}",
            font_size=34,
            color=WHITE,
        )
        soft_eq.next_to(soft_title, DOWN, buff=0.4)

        self.play(
            FadeOut(output_label),
            Write(soft_title),
            run_time=0.6,
        )
        self.play(Write(soft_eq), run_time=0.8)
        self.wait(0.5)

        # --- Flow diagram: logits -> softmax -> probabilities ---
        flow_logits = Text("logits", font_size=24, color=GREY_B)
        flow_arrow1 = Arrow(ORIGIN, RIGHT * 1.2, color=GREY_B, stroke_width=2)
        flow_softmax = Text("softmax", font_size=24, color=HIGHLIGHT_COLOR)
        flow_arrow2 = Arrow(ORIGIN, RIGHT * 1.2, color=GREY_B, stroke_width=2)
        flow_probs = Text("P(next char)", font_size=24, color=WHITE)

        flow = VGroup(
            flow_logits, flow_arrow1, flow_softmax, flow_arrow2, flow_probs
        ).arrange(RIGHT, buff=0.2)
        flow.next_to(soft_eq, DOWN, buff=0.5)

        self.play(
            LaggedStart(
                FadeIn(flow_logits),
                GrowArrow(flow_arrow1),
                FadeIn(flow_softmax),
                GrowArrow(flow_arrow2),
                FadeIn(flow_probs),
                lag_ratio=0.2,
            ),
            run_time=1.2,
        )
        self.wait(0.5)

        # --- Clear for bar charts ---
        self.play(
            FadeOut(soft_title), FadeOut(soft_eq), FadeOut(flow),
            run_time=0.5,
        )

        # --- Random init bar chart: garbage distribution ---
        random_probs = RANDOM_INIT_PROBS[(".", ".")]
        random_chars = [p[0] for p in random_probs]
        random_vals = [p[1] for p in random_probs]

        chart_random = BarChart(
            values=random_vals,
            bar_names=random_chars,
            y_range=[0, max(random_vals) * 1.3, 0.05],
            x_length=8,
            y_length=2.8,
            bar_width=0.55,
            bar_colors=[GREY_B],
            x_axis_config={"font_size": 20},
            y_axis_config={"font_size": 16},
        )
        chart_random.next_to(title, DOWN, buff=0.6)

        random_title = Text(
            'P(next | ".", ".")  \u2014  Before Training',
            font_size=26,
            color=GREY_B,
        )
        random_title.next_to(chart_random, UP, buff=0.3)

        random_note = Text(
            "Random weights \u2192 near-uniform, nonsensical",
            font_size=22,
            color=GREY_B,
        )
        random_note.next_to(chart_random, DOWN, buff=0.3)

        self.play(
            FadeIn(chart_random),
            FadeIn(random_title),
            run_time=0.8,
        )
        self.play(FadeIn(random_note, shift=UP * 0.1), run_time=0.4)
        self.wait(1.2)

        # --- Trained bar chart: peaked distribution ---
        trained_probs = TRAINED_PROBS[(".", ".")]
        trained_chars = [p[0] for p in trained_probs]
        trained_vals = [p[1] for p in trained_probs]

        chart_trained = BarChart(
            values=trained_vals,
            bar_names=trained_chars,
            y_range=[0, max(trained_vals) * 1.3, 0.05],
            x_length=8,
            y_length=2.8,
            bar_width=0.55,
            bar_colors=[HIGHLIGHT_COLOR],
            x_axis_config={"font_size": 20},
            y_axis_config={"font_size": 16},
        )
        chart_trained.move_to(chart_random)

        trained_title = Text(
            'P(next | ".", ".")  \u2014  After Training',
            font_size=26,
            color=HIGHLIGHT_COLOR,
        )
        trained_title.next_to(chart_trained, UP, buff=0.3)

        trained_note = Text(
            '"a" dominates \u2014 most names start with "a"',
            font_size=22,
            color=WHITE,
        )
        trained_note.next_to(chart_trained, DOWN, buff=0.3)

        self.play(
            ReplacementTransform(chart_random, chart_trained),
            ReplacementTransform(random_title, trained_title),
            ReplacementTransform(random_note, trained_note),
            run_time=1.2,
        )
        self.wait(1.2)

        # --- AHA moment ---
        aha = Text(
            "Training made these connections meaningful",
            font_size=32,
            color=HIGHLIGHT_COLOR,
        )
        aha.to_edge(DOWN, buff=0.6)
        aha_box = SurroundingRectangle(
            aha, color=HIGHLIGHT_COLOR, buff=0.15, stroke_width=2,
            fill_color=HIGHLIGHT_COLOR, fill_opacity=0.08,
        )
        self.play(
            FadeIn(aha, shift=UP * 0.2),
            Create(aha_box),
            run_time=0.8,
        )
        self.play(
            Indicate(aha, color=WHITE, scale_factor=1.05),
            run_time=0.6,
        )
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
