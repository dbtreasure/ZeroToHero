import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    BG_COLOR,
    EMBED_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
)


class Scene2_BengioPaper(Scene):
    """The Paper: Bengio 2003 (~45s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        # Paper title + authors
        paper_title = Text(
            "A Neural Probabilistic Language Model",
            font_size=36, color=TITLE_COLOR,
        )
        paper_title.to_edge(UP, buff=0.5)

        authors = Text(
            "Bengio, Ducharme, Vincent, Jauvin (2003)",
            font_size=24, color=GREY_B,
        )
        authors.next_to(paper_title, DOWN, buff=0.2)

        self.play(Write(paper_title), run_time=0.8)
        self.play(FadeIn(authors), run_time=0.5)
        self.wait(0.5)

        # Core problem
        problem = Text(
            "The curse of dimensionality —\nmost sequences never appear in training data",
            font_size=24, color=WHITE,
            line_spacing=1.3,
        )
        problem.next_to(authors, DOWN, buff=0.5)
        self.play(FadeIn(problem, shift=UP * 0.1), run_time=0.6)
        self.wait(1.0)

        # Three key ideas as numbered boxes
        ideas = [
            "1.  Give each word a feature vector",
            "2.  Express P(next) using those vectors",
            "3.  Learn representations AND predictions together",
        ]

        idea_boxes = []
        for idea_text in ideas:
            box = RoundedRectangle(
                corner_radius=0.12, width=8.5, height=0.6,
                fill_color=EMBED_COLOR, fill_opacity=0.08,
                stroke_color=EMBED_COLOR, stroke_width=1.5,
            )
            label = Text(idea_text, font_size=22, color=WHITE)
            label.move_to(box)
            idea_boxes.append(VGroup(box, label))

        ideas_group = VGroup(*idea_boxes).arrange(DOWN, buff=0.15)
        ideas_group.next_to(problem, DOWN, buff=0.5)

        # Fade out problem to make room, then show ideas
        self.play(FadeOut(problem), run_time=0.4)
        ideas_group.next_to(authors, DOWN, buff=0.5)

        self.play(
            LaggedStart(
                *[FadeIn(box, shift=RIGHT * 0.15) for box in idea_boxes],
                lag_ratio=0.25,
            ),
            run_time=1.2,
        )
        self.wait(1.0)

        # Key insight box
        insight_text = Text(
            "Similar words get similar vectors —\nthe model generalizes to unseen sequences",
            font_size=24, color=WHITE,
            line_spacing=1.3,
        )
        insight_text.next_to(ideas_group, DOWN, buff=0.5)

        insight_rect = SurroundingRectangle(
            insight_text, color=HIGHLIGHT_COLOR,
            fill_color=HIGHLIGHT_COLOR, fill_opacity=0.08,
            corner_radius=0.12, buff=0.2,
        )

        self.play(
            FadeIn(insight_rect),
            FadeIn(insight_text),
            run_time=0.6,
        )
        self.play(Indicate(insight_rect, color=HIGHLIGHT_COLOR), run_time=0.8)
        self.wait(1.5)

        # Transition
        transition = Text(
            "We'll apply this at the character level —\n27 characters instead of 100,000 words",
            font_size=24, color=HIGHLIGHT_COLOR,
            line_spacing=1.3,
        )
        transition.next_to(insight_rect, DOWN, buff=0.4)
        self.play(FadeIn(transition, shift=UP * 0.2), run_time=0.8)
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
