import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    BG_COLOR,
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
)
from data import SAMPLED_NAMES
from helpers import create_char_tile


class Scene8_Sampling(Scene):
    """Generating Names: MLP Edition (~45s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        # Title
        title = Text("Generating Names: MLP Edition", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Show 3-char context window
        ctx_label = Text("3-character context window", font_size=22, color=GREY_B)
        ctx_label.next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(ctx_label), run_time=0.4)

        # Steps to generate "carmah":
        # (.,.,.) -> c  -> (.,.,c) -> a  -> (.,c,a) -> r  -> (c,a,r) -> m
        # -> (a,r,m) -> a  -> (r,m,a) -> h  -> (m,a,h) -> STOP
        steps = [
            (".", ".", ".", "c"),
            (".", ".", "c", "a"),
            (".", "c", "a", "r"),
            ("c", "a", "r", "m"),
            ("a", "r", "m", "a"),
            ("r", "m", "a", "h"),
            ("m", "a", "h", "."),  # STOP
        ]

        # Create the 3 context slots
        window_tiles = VGroup(*[create_char_tile(".") for _ in range(3)])
        window_tiles.arrange(RIGHT, buff=0.1)
        window_tiles.move_to(UP * 1.0)

        # Window bracket
        window_bracket = Brace(window_tiles, DOWN, color=GREY_B)
        window_text = Text("context", font_size=18, color=GREY_B)
        window_text.next_to(window_bracket, DOWN, buff=0.1)

        self.play(
            FadeIn(window_tiles),
            FadeIn(window_bracket),
            FadeIn(window_text),
            run_time=0.5,
        )
        self.wait(0.5)

        # Output area for generated letters
        output_label = Text("output:", font_size=20, color=GREY_B)
        output_label.move_to(DOWN * 0.5 + LEFT * 3)
        self.play(FadeIn(output_label), run_time=0.3)

        generated_letters = []
        letter_group = VGroup()
        letter_group.next_to(output_label, RIGHT, buff=0.2)

        for step_i, (c1, c2, c3, sampled) in enumerate(steps):
            # Update context window tiles
            new_tiles = VGroup(
                create_char_tile(c1),
                create_char_tile(c2),
                create_char_tile(c3),
            )
            new_tiles.arrange(RIGHT, buff=0.1)
            new_tiles.move_to(window_tiles)

            self.play(
                FadeOut(window_tiles, shift=UP * 0.2),
                FadeIn(new_tiles, shift=UP * 0.2),
                run_time=0.35,
            )
            window_tiles = new_tiles

            # Show sampling arrow and result
            arrow = Arrow(
                window_tiles.get_right() + RIGHT * 0.3,
                window_tiles.get_right() + RIGHT * 1.5,
                color=HIGHLIGHT_COLOR,
                stroke_width=2,
                max_tip_length_to_length_ratio=0.2,
            )
            self.play(GrowArrow(arrow), run_time=0.2)

            if sampled == ".":
                # STOP token
                stop_text = Text("STOP", font_size=24, color=RED_B)
                stop_text.next_to(arrow, RIGHT, buff=0.15)
                self.play(FadeIn(stop_text), run_time=0.3)
                self.wait(0.8)
                self.play(FadeOut(arrow), FadeOut(stop_text), run_time=0.3)
                break

            # Show sampled character
            sampled_char = Text(sampled, font_size=30, color=CHAR_COLOR)
            sampled_char.next_to(arrow, RIGHT, buff=0.15)
            self.play(FadeIn(sampled_char, scale=1.3), run_time=0.25)
            self.wait(0.3)

            # Move letter to output row
            target_pos = output_label.get_right() + RIGHT * (0.4 + len(generated_letters) * 0.4)
            letter_copy = Text(sampled, font_size=28, color=WHITE)
            letter_copy.move_to(target_pos)

            self.play(
                ReplacementTransform(sampled_char, letter_copy),
                FadeOut(arrow),
                run_time=0.35,
            )
            generated_letters.append(letter_copy)
            self.wait(0.15)

        self.wait(0.5)

        # Reveal the full name with scale pulse
        name_reveal = Text("carmah", font_size=48, color=CHAR_COLOR)
        name_reveal.move_to(DOWN * 1.5)

        # Fade out the step-through elements
        fadeout_items = [window_tiles, window_bracket, window_text, output_label]
        fadeout_items.extend(generated_letters)
        self.play(
            *[FadeOut(m) for m in fadeout_items],
            FadeIn(name_reveal, scale=1.3),
            run_time=0.6,
        )

        # Scale pulse
        self.play(name_reveal.animate.scale(1.2), run_time=0.25)
        self.play(name_reveal.animate.scale(1 / 1.2), run_time=0.25)
        self.wait(1.0)

        # Grid of all 20 sampled names
        self.play(FadeOut(name_reveal), FadeOut(ctx_label), run_time=0.4)

        grid_title = Text("20 names sampled from the MLP:", font_size=24, color=GREY_B)
        grid_title.next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(grid_title), run_time=0.3)

        # Build 5x4 grid
        name_texts = VGroup()
        for name in SAMPLED_NAMES:
            t = Text(name, font_size=22, color=WHITE)
            name_texts.add(t)

        name_texts.arrange_in_grid(rows=5, cols=4, buff=(0.5, 0.25))
        name_texts.next_to(grid_title, DOWN, buff=0.35)

        # Safety: scale down if grid is too wide or tall for the frame
        if name_texts.width > 13:
            name_texts.scale(13 / name_texts.width)
        if name_texts.get_bottom()[1] < -3.2:
            name_texts.scale((-3.2 - name_texts.get_top()[1]) / (name_texts.get_bottom()[1] - name_texts.get_top()[1]))

        self.play(
            LaggedStart(
                *[FadeIn(t, shift=UP * 0.1) for t in name_texts],
                lag_ratio=0.06,
            ),
            run_time=2.0,
        )
        self.wait(1.5)

        # Comparison note
        comparison = Text(
            "Longer names, more realistic structure than Lesson 2",
            font_size=22,
            color=HIGHLIGHT_COLOR,
        )
        comparison.next_to(name_texts, DOWN, buff=0.4)
        self.play(FadeIn(comparison), run_time=0.5)
        self.wait(2.0)

        # End
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
