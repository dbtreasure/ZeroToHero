import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
    WINDOW_COLOR,
)
from data import (
    DATASET_NAMES,
    EMMA_CHARS,
    EMMA_TRIGRAMS,
    NUM_NAMES,
)
from helpers import create_char_tile


class Scene1_TheProblem(Scene):
    """The Problem: Generating Names (~45s)"""

    def construct(self):
        title = Text("The Problem: Generating Names", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=1.0)
        self.wait(0.3)

        # Show dataset names
        name_texts = [Text(name, font_size=36, color=WHITE) for name in DATASET_NAMES]
        row1 = VGroup(*name_texts[:5]).arrange(RIGHT, buff=0.6)
        row2 = VGroup(*name_texts[5:]).arrange(RIGHT, buff=0.6)
        names_group = VGroup(row1, row2).arrange(DOWN, buff=0.4)
        names_group.next_to(title, DOWN, buff=0.6)

        self.play(
            LaggedStart(*[FadeIn(t, shift=UP * 0.2) for t in name_texts], lag_ratio=0.1),
            run_time=2.0,
        )
        self.wait(0.3)

        count_text = Text(f"{NUM_NAMES:,} names in dataset", font_size=28, color=GREY_B)
        count_text.next_to(names_group, DOWN, buff=0.4)
        self.play(FadeIn(count_text, shift=UP * 0.1), run_time=0.5)
        self.wait(0.5)

        # Highlight "emma"
        emma_text = name_texts[0]
        self.play(Indicate(emma_text, color=CHAR_COLOR, scale_factor=1.3), run_time=0.8)
        self.wait(0.3)

        # Explain why emma
        why_emma = Text("short name — easy to trace by hand", font_size=22, color=GREY_B)
        why_emma.next_to(count_text, DOWN, buff=0.3)
        self.play(FadeIn(why_emma, shift=UP * 0.1), run_time=0.4)
        self.wait(0.6)

        others = [t for t in name_texts if t is not emma_text]
        self.play(*[FadeOut(t) for t in others], FadeOut(count_text), FadeOut(why_emma), run_time=0.6)
        self.play(emma_text.animate.move_to(ORIGIN + UP * 0.5).scale(1.3), run_time=0.6)
        self.wait(0.3)

        # Break into padded characters
        char_squares = [create_char_tile(ch) for ch in EMMA_CHARS]
        chars_row = VGroup(*char_squares).arrange(RIGHT, buff=0.15)
        chars_row.move_to(ORIGIN + UP * 0.5)

        pad_label = Text('add "." padding for start/end', font_size=22, color=GREY_B)
        pad_label.next_to(chars_row, DOWN, buff=0.3)

        self.play(
            FadeOut(emma_text),
            LaggedStart(*[FadeIn(cs, shift=DOWN * 0.2) for cs in char_squares], lag_ratio=0.08),
            run_time=1.2,
        )
        self.play(FadeIn(pad_label, shift=UP * 0.1), run_time=0.4)
        self.wait(0.5)

        # Sliding window
        window = SurroundingRectangle(
            VGroup(*char_squares[:3]),
            color=WINDOW_COLOR, buff=0.1, corner_radius=0.12, stroke_width=3,
        )

        self.play(FadeOut(pad_label), run_time=0.3)
        self.play(Create(window), run_time=0.5)

        current_label = None
        for i, ((c1, c2), target) in enumerate(EMMA_TRIGRAMS):
            new_label = Text(f"({c1}, {c2}) \u2192 {target}", font_size=30, color=WHITE)
            new_label.next_to(chars_row, DOWN, buff=1.2)

            if i == 0:
                self.play(FadeIn(new_label, shift=UP * 0.1), run_time=0.4)
                current_label = new_label
            else:
                target_group = VGroup(*char_squares[i : i + 3])
                new_window = SurroundingRectangle(
                    target_group,
                    color=WINDOW_COLOR, buff=0.1, corner_radius=0.12, stroke_width=3,
                )
                self.play(
                    Transform(window, new_window),
                    FadeOut(current_label, shift=DOWN * 0.1),
                    FadeIn(new_label, shift=UP * 0.1),
                    run_time=0.6,
                )
                current_label = new_label

            target_idx = i + 2
            self.play(char_squares[target_idx][1].animate.set_color(HIGHLIGHT_COLOR), run_time=0.3)
            self.play(char_squares[target_idx][1].animate.set_color(CHAR_COLOR), run_time=0.2)
            self.wait(0.3)

        self.wait(0.3)

        question = Text("Given two characters, predict the next one", font_size=34, color=HIGHLIGHT_COLOR)
        question.to_edge(DOWN, buff=0.8)
        self.play(Write(question), run_time=1.2)
        self.wait(2.0)
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
