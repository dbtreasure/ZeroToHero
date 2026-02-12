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
from data import LOSS_CURVE


def loss_terrain(x, y):
    """Loss landscape function with valleys, ridges, and a local minimum."""
    return (
        0.5 * (x**2 + y**2)
        + 0.3 * math.sin(5 * x) * math.cos(5 * y)
        + 0.2 * x
    )


class Scene7_LossLandscape(ThreeDScene):
    """The Loss Landscape: 3D visualization of gradient descent (~85s)"""

    def construct(self):
        # Camera setup
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES)

        # Title (fixed in frame so it stays readable)
        title = Text("The Loss Landscape", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.add_fixed_in_frame_mobjects(title)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # 3D axes
        axes = ThreeDAxes(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            z_range=[0, 6, 1],
            x_length=6,
            y_length=6,
            z_length=4,
            axis_config={"include_tip": False, "color": GREY_B},
        )

        # Surface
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

        # Axis labels
        w1_label = Text("W\u2081", font_size=20, color=GREY_B)
        w1_label.next_to(axes.x_axis, DOWN + RIGHT, buff=0.1)
        w2_label = Text("W\u2082", font_size=20, color=GREY_B)
        w2_label.next_to(axes.y_axis, DOWN + LEFT, buff=0.1)
        z_label = Text("loss", font_size=20, color=GREY_B)
        z_label.next_to(axes.z_axis, UP, buff=0.1)

        self.play(
            Create(axes),
            Create(surface),
            run_time=2.0,
        )
        self.wait(0.5)

        # Start slow camera rotation so viewer sees 3D depth
        self.begin_ambient_camera_rotation(rate=0.12)

        # --- Gradient descent ball ---
        # Map real loss values to positions on the terrain.
        # We'll trace a path from high loss to low, then back up for overfitting.
        iters = sorted(LOSS_CURVE.keys())
        loss_vals = [LOSS_CURVE[it] for it in iters]

        # Map loss values to (x, y) positions on the surface.
        # The descent moves from upper-right toward the valley center,
        # then drifts slightly away for overfitting.
        loss_min = min(loss_vals)
        loss_max = max(loss_vals)

        def loss_to_xy(loss_val, index, total):
            """Map a loss value and step index to an (x,y) position on the landscape."""
            # Normalized progress 0..1
            t = index / max(total - 1, 1)
            # Start at (2.0, 1.5) and head toward the minimum near (-0.2, 0)
            start_x, start_y = 2.0, 1.5
            end_x, end_y = -0.2, 0.0
            x = start_x + (end_x - start_x) * t
            y = start_y + (end_y - start_y) * t
            return x, y

        # Build positions
        ball_positions = []
        for i, (it, lv) in enumerate(zip(iters, loss_vals)):
            x, y = loss_to_xy(lv, i, len(iters))
            z = loss_terrain(x, y)
            ball_positions.append((x, y, z, it, lv))

        # Create the ball at the starting position
        sx, sy, sz = ball_positions[0][0], ball_positions[0][1], ball_positions[0][2]
        ball = Sphere(radius=0.1, color=LOSS_COLOR, resolution=(12, 12))
        ball.set_color(LOSS_COLOR)
        ball.move_to(axes.c2p(sx, sy, sz))

        # Loss tracker text (fixed in frame)
        loss_text = Text(
            f"iteration 0  |  loss = {ball_positions[0][4]:.3f}",
            font_size=24,
            color=LOSS_COLOR,
        )
        loss_text.to_edge(DOWN, buff=0.6)
        self.add_fixed_in_frame_mobjects(loss_text)

        self.play(FadeIn(ball, scale=1.5), FadeIn(loss_text), run_time=0.5)
        self.wait(0.3)

        # Animate the ball rolling through each position
        prev_loss = ball_positions[0][4]
        overfit_mobjects = []

        for i in range(1, len(ball_positions)):
            x, y, z, it, lv = ball_positions[i]
            new_pos = axes.c2p(x, y, z)

            # Speed: slower near the bottom, faster at the start
            if i <= 3:
                rt = 0.6
            elif i <= 5:
                rt = 0.8
            else:
                rt = 1.0

            # New loss label
            new_loss_text = Text(
                f"iteration {it}  |  loss = {lv:.3f}",
                font_size=24,
                color=LOSS_COLOR,
            )
            new_loss_text.to_edge(DOWN, buff=0.6)
            self.add_fixed_in_frame_mobjects(new_loss_text)

            self.play(
                ball.animate.move_to(new_pos),
                FadeOut(loss_text),
                FadeIn(new_loss_text),
                run_time=rt,
                rate_func=smooth,
            )
            loss_text = new_loss_text

            # Detect overfitting: loss went up
            if lv > prev_loss:
                overfit_label = Text(
                    "Loss went UP! Overfitting.",
                    font_size=22,
                    color=WEIGHT_NEG,
                )
                overfit_label.next_to(loss_text, UP, buff=0.2)
                self.add_fixed_in_frame_mobjects(overfit_label)
                self.play(FadeIn(overfit_label, shift=UP * 0.15), run_time=0.5)
                overfit_mobjects.append(overfit_label)
                self.wait(1.0)

                hint = Text(
                    "More data or regularization would help",
                    font_size=18,
                    color=GREY_B,
                )
                hint.next_to(overfit_label, UP, buff=0.15)
                self.add_fixed_in_frame_mobjects(hint)
                self.play(FadeIn(hint), run_time=0.4)
                overfit_mobjects.append(hint)
                self.wait(1.5)

            prev_loss = lv

        self.wait(1.5)

        # Stop rotation and fade out
        self.stop_ambient_camera_rotation()
        self.wait(0.5)

        all_mobjects = [m for m in self.mobjects]
        self.play(*[FadeOut(mob) for mob in all_mobjects], run_time=0.8)
