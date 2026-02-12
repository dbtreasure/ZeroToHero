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
from data import (
    SAMPLED_NAMES,
    TRAINED_PROBS,
)
from helpers import create_char_tile, create_prob_bar_chart


class Scene9_Sampling(Scene):
    """Generating Names: Sampling with mini probability charts (~45s)"""

    def construct(self):
        title = Text("Generating Names: Sampling", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Steps to generate "dante":
        # (., .) -> d, (., d) -> a, (d, a) -> n, (a, n) -> t, (n, t) -> e, (t, e) -> .
        steps = [
            (".", ".", "d"),
            (".", "d", "a"),
            ("d", "a", "n"),
            ("a", "n", "t"),
            ("n", "t", "e"),
            ("t", "e", "."),
        ]

        # Create empty scrabble tile slots
        num_slots = 7
        slots = []
        for _ in range(num_slots):
            slot = RoundedRectangle(
                corner_radius=0.1,
                width=0.75,
                height=0.85,
                fill_color=BG_COLOR,
                fill_opacity=1,
                stroke_color=GREY_B,
                stroke_width=2,
            )
            slots.append(slot)
        slots_row = VGroup(*slots).arrange(RIGHT, buff=0.12)
        slots_row.move_to(UP * 1.2)

        self.play(FadeIn(slots_row), run_time=0.5)

        # Context display
        context_text = Text("context: (., .)", font_size=24, color=GREY_B)
        context_text.next_to(slots_row, DOWN, buff=0.4)
        self.play(FadeIn(context_text), run_time=0.3)

        # Step through sampling
        generated_letters = []
        for step_i, (c1, c2, sampled) in enumerate(steps):
            # Update context display
            new_ctx = Text(f"context: ({c1}, {c2})", font_size=24, color=GREY_B)
            new_ctx.move_to(context_text)
            self.play(
                ReplacementTransform(context_text, new_ctx),
                run_time=0.3,
            )
            context_text = new_ctx

            # Show mini probability chart if this context exists in TRAINED_PROBS
            prob_key = (c1, c2)
            mini_group = None
            if prob_key in TRAINED_PROBS:
                mini_chart, mini_title = create_prob_bar_chart(
                    TRAINED_PROBS[prob_key],
                    f"{c1}, {c2}",
                    max_bars=10,
                )
                mini_group = VGroup(mini_title, mini_chart)
                mini_group.scale(0.4)
                mini_group.next_to(context_text, DOWN, buff=0.25)

                self.play(FadeIn(mini_group), run_time=0.4)

                # Sampling annotation
                sample_note = Text(
                    f'sample \u2192 "{sampled}"',
                    font_size=20,
                    color=HIGHLIGHT_COLOR,
                )
                sample_note.next_to(mini_group, DOWN, buff=0.15)
                self.play(FadeIn(sample_note), run_time=0.3)
                self.wait(0.8)

                if sampled == ".":
                    # Stop token
                    stop_text = Text("STOP", font_size=22, color=RED_B)
                    stop_text.next_to(sample_note, RIGHT, buff=0.2)
                    self.play(FadeIn(stop_text), run_time=0.3)
                    self.wait(0.5)
                    self.play(
                        FadeOut(mini_group),
                        FadeOut(sample_note),
                        FadeOut(stop_text),
                        run_time=0.3,
                    )
                    break

                # Letter flies into slot
                letter = Text(sampled, font_size=34, color=CHAR_COLOR)
                letter.move_to(sample_note.get_right() + RIGHT * 0.4)
                self.play(FadeIn(letter, scale=1.5), run_time=0.2)

                target_slot = slots[step_i]
                self.play(
                    letter.animate.move_to(target_slot).set_color(WHITE),
                    target_slot.animate.set_stroke(color=HIGHLIGHT_COLOR),
                    FadeOut(mini_group),
                    FadeOut(sample_note),
                    run_time=0.5,
                )
                generated_letters.append(letter)
                self.wait(0.15)

            else:
                # No chart available for this context -- just show sampling text
                sample_text = Text("sample \u2192", font_size=22, color=HIGHLIGHT_COLOR)
                sample_text.next_to(context_text, RIGHT, buff=0.3)
                self.play(FadeIn(sample_text), run_time=0.2)

                if sampled == ".":
                    stop_text = Text("STOP", font_size=22, color=RED_B)
                    stop_text.next_to(sample_text, RIGHT, buff=0.2)
                    self.play(FadeIn(stop_text), run_time=0.3)
                    self.wait(0.5)
                    self.play(FadeOut(sample_text), FadeOut(stop_text), run_time=0.3)
                    break

                letter = Text(sampled, font_size=34, color=CHAR_COLOR)
                letter.next_to(sample_text, RIGHT, buff=0.3)
                self.play(FadeIn(letter, scale=1.5), run_time=0.2)

                target_slot = slots[step_i]
                self.play(
                    letter.animate.move_to(target_slot).set_color(WHITE),
                    target_slot.animate.set_stroke(color=HIGHLIGHT_COLOR),
                    run_time=0.4,
                )
                generated_letters.append(letter)
                self.play(FadeOut(sample_text), run_time=0.15)
                self.wait(0.15)

        self.wait(0.5)

        # Reveal the full name with emphasis
        name_reveal = Text("dante", font_size=48, color=CHAR_COLOR)
        name_reveal.next_to(slots_row, DOWN, buff=0.8)
        self.play(
            FadeOut(context_text),
            FadeIn(name_reveal, scale=1.3),
            run_time=0.8,
        )
        # Scale pulse for emotional peak
        self.play(name_reveal.animate.scale(1.15), run_time=0.3)
        self.play(name_reveal.animate.scale(1 / 1.15), run_time=0.3)
        self.wait(2.0)

        # Show more sampled names
        more_label = Text("More samples from the model:", font_size=24, color=GREY_B)
        more_label.next_to(name_reveal, DOWN, buff=0.5)
        self.play(FadeIn(more_label), run_time=0.3)

        other_names = [n for n in SAMPLED_NAMES if n != "dante"][:6]
        sample_texts = VGroup()
        for name in other_names:
            t = Text(name, font_size=32, color=WHITE)
            sample_texts.add(t)

        sample_texts.arrange_in_grid(rows=2, cols=3, buff=(0.6, 0.3))
        sample_texts.next_to(more_label, DOWN, buff=0.3)

        self.play(
            LaggedStart(
                *[FadeIn(t, shift=UP * 0.1) for t in sample_texts],
                lag_ratio=0.15,
            ),
            run_time=1.5,
        )
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
