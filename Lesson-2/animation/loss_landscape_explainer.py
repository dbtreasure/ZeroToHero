import sys
import os
import math

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
    WEIGHT_NEG,
)


def loss_terrain(x, y):
    """Loss landscape function with valleys, ridges, and a local minimum."""
    return (
        0.5 * (x**2 + y**2)
        + 0.3 * math.sin(5 * x) * math.cos(5 * y)
        + 0.2 * x
    )


class LossLandscapeExplainer(ThreeDScene):
    """Explainer: the loss surface is a function of the weights, not the inputs (~20s)"""

    def construct(self):
        # ── Camera setup ──
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES)

        # ── Title (fixed in frame) ──
        title = Text("What Is the Loss Landscape?", font_size=40, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.4)
        self.add_fixed_in_frame_mobjects(title)

        # ── 3D axes ──
        axes = ThreeDAxes(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            z_range=[0, 6, 1],
            x_length=6,
            y_length=6,
            z_length=4,
            axis_config={"include_tip": False, "color": GREY_B},
        )

        # Large axis labels
        w1_label = Text("Weight 1 (W\u2081)", font_size=28, color=GREY_A)
        w1_label.next_to(axes.x_axis, DOWN + RIGHT, buff=0.15)
        w2_label = Text("Weight 2 (W\u2082)", font_size=28, color=GREY_A)
        w2_label.next_to(axes.y_axis, DOWN + LEFT, buff=0.15)
        z_label = Text("Loss", font_size=28, color=GREY_A)
        z_label.next_to(axes.z_axis, UP, buff=0.15)

        # ── Surface ──
        surface = Surface(
            lambda u, v: axes.c2p(u, v, loss_terrain(u, v)),
            u_range=[-2.8, 2.8],
            v_range=[-2.8, 2.8],
            resolution=(40, 40),
            fill_opacity=0.7,
            stroke_width=0.3,
            stroke_color=GREY_D,
        )
        surface.set_fill_by_value(
            axes=axes,
            colorscale=[
                (BLUE_B, 0.5),
                (GREEN_B, 1.5),
                (YELLOW, 3.0),
                (ORANGE, 4.5),
                (RED_B, 6.0),
            ],
            axis=2,
        )

        # ═══════════════════════════════════════════════════════
        # Phase 1 — Setup (~3s): Fade in surface + axes + labels
        # ═══════════════════════════════════════════════════════
        self.play(
            Write(title),
            Create(axes),
            Create(surface),
            run_time=2.0,
        )
        self.wait(0.3)

        self.begin_ambient_camera_rotation(rate=0.08)
        self.wait(0.7)

        # ═══════════════════════════════════════════════════════
        # Phase 2 — "Pick a point" (~5s)
        # ═══════════════════════════════════════════════════════
        # Place a glowing dot at a specific (W1, W2) position
        pick_x, pick_y = 1.5, 1.0
        pick_z = loss_terrain(pick_x, pick_y)
        dot_pos = axes.c2p(pick_x, pick_y, pick_z)

        dot = Sphere(radius=0.12, color=LOSS_COLOR, resolution=(12, 12))
        dot.set_color(LOSS_COLOR)
        dot.move_to(dot_pos)

        # Glow effect: a slightly larger transparent sphere
        glow = Sphere(radius=0.2, color=LOSS_COLOR, resolution=(8, 8))
        glow.set_color(LOSS_COLOR)
        glow.set_opacity(0.3)
        glow.move_to(dot_pos)

        # Arrow pointing to the dot with label
        arrow_label = Text("Current weights", font_size=26, color=LOSS_COLOR)
        arrow_label.move_to(dot_pos + np.array([1.2, 0.5, 1.0]))

        arrow = Arrow3D(
            start=dot_pos + np.array([0.9, 0.35, 0.75]),
            end=dot_pos + np.array([0.15, 0.05, 0.05]),
            color=LOSS_COLOR,
        )

        self.play(
            FadeIn(dot, scale=2),
            FadeIn(glow, scale=2),
            run_time=0.8,
        )
        self.play(
            Create(arrow),
            FadeIn(arrow_label),
            run_time=0.8,
        )

        # Fixed-in-frame annotation below the surface
        annotation_p2 = VGroup(
            Text("For these weights, compute loss", font_size=22, color=WHITE),
            Text("over ALL training examples:", font_size=22, color=WHITE),
            Text("Loss = \u2212\u03a3 log P(correct | weights)", font_size=22, color=HIGHLIGHT_COLOR),
        ).arrange(DOWN, buff=0.12)
        annotation_p2.to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(annotation_p2)
        self.play(FadeIn(annotation_p2, shift=UP * 0.2), run_time=0.8)
        self.wait(2.6)

        # ═══════════════════════════════════════════════════════
        # Phase 3 — "The whole surface" (~4s)
        # ═══════════════════════════════════════════════════════
        annotation_p3 = Text(
            "Each point = one set of weights \u2192 one loss value",
            font_size=24,
            color=HIGHLIGHT_COLOR,
        )
        annotation_p3.to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(annotation_p3)

        self.play(
            FadeOut(dot),
            FadeOut(glow),
            FadeOut(arrow),
            FadeOut(arrow_label),
            FadeOut(annotation_p2),
            FadeIn(annotation_p3, shift=UP * 0.2),
            run_time=1.0,
        )
        self.wait(3.0)

        # ═══════════════════════════════════════════════════════
        # Phase 4 — Gradient descent path (~5s)
        # ═══════════════════════════════════════════════════════
        # Build a path from a high point to the valley
        num_steps = 60
        start_x, start_y = 2.2, 1.8
        end_x, end_y = -0.2, 0.0

        path_points = []
        for i in range(num_steps + 1):
            t = i / num_steps
            # Smooth interpolation with some curve
            px = start_x + (end_x - start_x) * t
            py = start_y + (end_y - start_y) * t
            # Add a slight sinusoidal wander for realism
            px += 0.15 * math.sin(t * math.pi * 2)
            py += 0.1 * math.cos(t * math.pi * 3)
            pz = loss_terrain(px, py)
            path_points.append(axes.c2p(px, py, pz + 0.05))

        # Create the traced path line
        path_line = VMobject(color=WEIGHT_NEG, stroke_width=3)
        path_line.set_points_smoothly(path_points)

        # Ball that follows the path
        ball = Sphere(radius=0.1, color=LOSS_COLOR, resolution=(12, 12))
        ball.set_color(LOSS_COLOR)
        ball.move_to(path_points[0])

        annotation_p4 = Text(
            "Gradient descent: adjust weights to roll downhill",
            font_size=24,
            color=HIGHLIGHT_COLOR,
        )
        annotation_p4.to_edge(DOWN, buff=0.5)
        self.add_fixed_in_frame_mobjects(annotation_p4)

        self.play(
            FadeOut(annotation_p3),
            FadeIn(annotation_p4, shift=UP * 0.2),
            FadeIn(ball, scale=1.5),
            run_time=0.8,
        )

        # Animate ball along path while drawing the trail
        self.play(
            MoveAlongPath(ball, path_line),
            Create(path_line),
            run_time=4.0,
            rate_func=smooth,
        )
        self.wait(0.2)

        # ═══════════════════════════════════════════════════════
        # Phase 5 — Key takeaway (~3s)
        # ═══════════════════════════════════════════════════════
        self.stop_ambient_camera_rotation()

        # Fade out everything
        all_3d = [axes, surface, ball, path_line, w1_label, w2_label, z_label]
        self.play(
            *[FadeOut(m) for m in all_3d],
            FadeOut(title),
            FadeOut(annotation_p4),
            run_time=0.8,
        )

        # Centered boxed takeaway text
        takeaway_lines = VGroup(
            Text("The loss is a function of the WEIGHTS", font_size=32, color=TITLE_COLOR),
            Text("(not the inputs)", font_size=28, color=LOSS_COLOR),
            Text("", font_size=10),
            Text("Inputs are fixed \u2014 weights change during training", font_size=24, color=GREY_A),
        ).arrange(DOWN, buff=0.2)

        box = SurroundingRectangle(
            takeaway_lines,
            color=HIGHLIGHT_COLOR,
            buff=0.4,
            corner_radius=0.1,
            stroke_width=2.5,
        )

        takeaway_group = VGroup(box, takeaway_lines)
        takeaway_group.move_to(ORIGIN)

        self.add_fixed_in_frame_mobjects(takeaway_group)
        self.play(FadeIn(takeaway_group, scale=0.9), run_time=1.0)
        self.wait(2.0)
