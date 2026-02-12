import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    EMBED_COLOR,
    HIDDEN_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
)
from helpers import create_tanh_curve


def build_nn_diagram(layer_sizes, node_radius=0.12, layer_spacing=1.5, node_spacing=0.4):
    """Build a simple neural network diagram with circles and lines."""
    layers = []
    all_nodes = VGroup()
    for size in layer_sizes:
        layer = VGroup()
        for _ in range(size):
            node = Circle(
                radius=node_radius,
                fill_color=BLUE_B,
                fill_opacity=0.3,
                stroke_color=BLUE_B,
                stroke_width=1.5,
            )
            layer.add(node)
        layer.arrange(DOWN, buff=node_spacing - 2 * node_radius)
        layers.append(layer)
        all_nodes.add(layer)
    all_nodes.arrange(RIGHT, buff=layer_spacing)

    # Draw connections
    connections = VGroup()
    for i in range(len(layers) - 1):
        for n1 in layers[i]:
            for n2 in layers[i + 1]:
                line = Line(
                    n1.get_right(), n2.get_left(),
                    color=GREY_D, stroke_width=0.6, stroke_opacity=0.4,
                )
                connections.add(line)

    return VGroup(connections, all_nodes), layers


class Scene4_Architecture(Scene):
    """Meet the MLP (~50s)"""

    def construct(self):
        title = Text("Meet the MLP", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- Architecture pipeline diagram ---
        box_data = [
            ("3 chars", GREY_B),
            ("C lookup", EMBED_COLOR),
            ("30-dim\nconcat", EMBED_COLOR),
            ("W1 + b1", HIDDEN_COLOR),
            ("200\nneurons", HIDDEN_COLOR),
            ("tanh", HIGHLIGHT_COLOR),
            ("W2 + b2", BLUE_B),
            ("27 logits", BLUE_B),
            ("softmax", ORANGE),
            ("P(next)", WHITE),
        ]

        boxes = VGroup()
        for label_text, color in box_data:
            box = RoundedRectangle(
                corner_radius=0.08,
                width=0.95,
                height=0.65,
                fill_color=color,
                fill_opacity=0.12,
                stroke_color=color,
                stroke_width=1.5,
            )
            txt = Text(label_text, font_size=12, color=color)
            txt.move_to(box)
            boxes.add(VGroup(box, txt))

        boxes.arrange(RIGHT, buff=0.12)
        boxes.scale_to_fit_width(12.5)
        boxes.next_to(title, DOWN, buff=0.5)

        # Arrows between boxes
        arrows = VGroup()
        for i in range(len(boxes) - 1):
            arr = Arrow(
                boxes[i].get_right(), boxes[i + 1].get_left(),
                buff=0.04, color=GREY_B, stroke_width=1.5,
                max_tip_length_to_length_ratio=0.3,
            )
            arrows.add(arr)

        self.play(
            LaggedStart(
                *[FadeIn(b, shift=RIGHT * 0.15) for b in boxes],
                lag_ratio=0.1,
            ),
            run_time=1.5,
        )
        self.play(
            LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.05),
            run_time=0.8,
        )
        self.wait(0.8)

        # Dimension annotations below
        dim_texts = [
            ("3", boxes[0]),
            ("3x10", boxes[2]),
            ("30x200", boxes[3]),
            ("200", boxes[4]),
            ("200", boxes[5]),
            ("200x27", boxes[6]),
            ("27", boxes[7]),
            ("27", boxes[8]),
        ]
        dim_labels = VGroup()
        for txt, box in dim_texts:
            d = Text(txt, font_size=13, color=GREY_B)
            d.next_to(box, DOWN, buff=0.08)
            dim_labels.add(d)

        self.play(FadeIn(dim_labels), run_time=0.4)
        self.wait(0.5)

        # --- Small tanh curve subplot ---
        axes, graph = create_tanh_curve()
        tanh_group = VGroup(axes, graph)
        tanh_group.scale(0.8)
        tanh_group.next_to(boxes, DOWN, buff=0.6).shift(LEFT * 2.5)

        tanh_label = Text("tanh: squashes to [-1, 1]", font_size=20, color=HIGHLIGHT_COLOR)
        tanh_label.next_to(tanh_group, DOWN, buff=0.15)

        # Dashed lines at y=1 and y=-1
        y1_line = DashedLine(
            axes.c2p(-4, 1), axes.c2p(4, 1),
            color=GREY_B, stroke_width=1, dash_length=0.05,
        )
        yn1_line = DashedLine(
            axes.c2p(-4, -1), axes.c2p(4, -1),
            color=GREY_B, stroke_width=1, dash_length=0.05,
        )

        self.play(
            Create(axes), Create(graph),
            FadeIn(y1_line), FadeIn(yn1_line),
            run_time=0.8,
        )
        self.play(FadeIn(tanh_label), run_time=0.3)
        self.wait(0.5)

        # --- Neural network visualization (hand-built) ---
        nn_group, nn_layers = build_nn_diagram(
            [5, 7, 4], node_radius=0.08, layer_spacing=1.0, node_spacing=0.28,
        )
        nn_group.scale(0.7)
        nn_group.next_to(boxes, DOWN, buff=0.6).shift(RIGHT * 2.5)

        nn_label = Text("30 \u2192 200 \u2192 27", font_size=18, color=GREY_B)
        nn_label.next_to(nn_group, DOWN, buff=0.15)

        self.play(FadeIn(nn_group), FadeIn(nn_label), run_time=0.5)

        # Simple forward pass: highlight layers left to right
        for layer in nn_layers:
            self.play(
                *[node.animate.set_fill(HIGHLIGHT_COLOR, opacity=0.7) for node in layer],
                run_time=0.4,
            )
            self.play(
                *[node.animate.set_fill(BLUE_B, opacity=0.3) for node in layer],
                run_time=0.3,
            )
        self.wait(0.5)

        # --- Clear for parameter count ---
        self.play(
            FadeOut(axes), FadeOut(graph), FadeOut(y1_line), FadeOut(yn1_line),
            FadeOut(tanh_label), FadeOut(nn_group), FadeOut(nn_label),
            FadeOut(dim_labels),
            run_time=0.5,
        )

        # --- Parameter count breakdown ---
        params = [
            ("C", "27 x 10", "270"),
            ("W1", "30 x 200", "6,000"),
            ("b1", "200", "200"),
            ("W2", "200 x 27", "5,400"),
            ("b2", "27", "27"),
        ]
        param_rows = VGroup()
        for name, shape, count in params:
            row = Text(
                f"{name:>3}  {shape:>10}  =  {count:>6}",
                font_size=22,
                font="Monospace",
                color=WHITE,
            )
            param_rows.add(row)
        param_rows.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        param_rows.next_to(boxes, DOWN, buff=0.5)

        self.play(
            LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in param_rows], lag_ratio=0.15),
            run_time=1.0,
        )
        self.wait(0.3)

        # Separator and total
        sep_y = param_rows.get_bottom()[1] - 0.1
        sep = Line(
            [param_rows.get_left()[0], sep_y, 0],
            [param_rows.get_right()[0], sep_y, 0],
            color=GREY_B, stroke_width=1,
        )
        total = Text(
            "Total: 11,897 parameters",
            font_size=24,
            color=HIGHLIGHT_COLOR,
        )
        total.next_to(sep, DOWN, buff=0.15).align_to(param_rows, LEFT)

        compare = Text(
            "vs 1,458 in Lesson 2  --  8x more",
            font_size=20,
            color=GREY_B,
        )
        compare.next_to(total, DOWN, buff=0.15)

        self.play(Create(sep), run_time=0.3)
        self.play(FadeIn(total), run_time=0.4)
        self.play(FadeIn(compare), run_time=0.4)
        self.wait(1.5)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
