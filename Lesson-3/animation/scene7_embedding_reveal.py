import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    BG_COLOR,
    CONSONANT_COLOR,
    HIGHLIGHT_COLOR,
    TITLE_COLOR,
    VOWEL_COLOR,
)
from data import ITOS
from training_snapshots import EMBEDDING_2D


class Scene7_EmbeddingReveal(Scene):
    """The Embedding Reveal -- THE AHA MOMENT (~70s)"""

    def construct(self):
        self.camera.background_color = BG_COLOR

        # Title
        title = Text("The Embedding Space", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Recall text
        recall = Text(
            "The embedding table C was initialized randomly",
            font_size=22,
            color=GREY_B,
        )
        recall.next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(recall), run_time=0.5)
        self.wait(0.5)

        # Build axes for scatter plot
        # Determine range from both initial and final positions
        all_x = [p[0] for p in EMBEDDING_2D[0]] + [p[0] for p in EMBEDDING_2D[199999]]
        all_y = [p[1] for p in EMBEDDING_2D[0]] + [p[1] for p in EMBEDDING_2D[199999]]
        x_pad = 0.3
        y_pad = 0.3
        x_min, x_max = min(all_x) - x_pad, max(all_x) + x_pad
        y_min, y_max = min(all_y) - y_pad, max(all_y) + y_pad

        axes = Axes(
            x_range=[x_min, x_max, 0.5],
            y_range=[y_min, y_max, 0.5],
            x_length=9,
            y_length=4.2,
            axis_config={"font_size": 14, "color": GREY_D, "stroke_width": 1},
            tips=False,
        )
        axes.move_to(DOWN * 0.15)

        ax_labels = VGroup(
            Text("C[:,0]", font_size=14, color=GREY_B).next_to(axes.x_axis, DOWN, buff=0.2),
            Text("C[:,1]", font_size=14, color=GREY_B).next_to(axes.y_axis, LEFT, buff=0.2),
        )

        self.play(FadeIn(axes), FadeIn(ax_labels), run_time=0.5)

        # Plot initial positions (all grey)
        initial_pos = EMBEDDING_2D[0]
        dots = []
        labels = []
        for i in range(27):
            ch = ITOS[i]
            pos = axes.c2p(initial_pos[i][0], initial_pos[i][1])
            dot = Dot(pos, radius=0.06, color=GREY, fill_opacity=0.7)
            label = Text(ch, font_size=14, color=GREY_B)
            label.next_to(dot, UR, buff=0.04)
            dots.append(dot)
            labels.append(label)

        dots_group = VGroup(*dots)
        labels_group = VGroup(*labels)

        self.play(
            LaggedStart(
                *[FadeIn(d, scale=0.5) for d in dots],
                lag_ratio=0.03,
            ),
            LaggedStart(
                *[FadeIn(l, scale=0.5) for l in labels],
                lag_ratio=0.03,
            ),
            run_time=1.2,
        )
        self.wait(1.0)

        # "No visible pattern" annotation
        no_pattern = Text("No visible pattern", font_size=20, color=GREY_B)
        no_pattern.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(no_pattern), run_time=0.4)
        self.wait(1.0)

        # Transition text
        self.play(FadeOut(recall), FadeOut(no_pattern), run_time=0.4)
        after_text = Text(
            "After 200,000 steps of training...",
            font_size=24,
            color=HIGHLIGHT_COLOR,
        )
        after_text.next_to(title, DOWN, buff=0.3)
        self.play(FadeIn(after_text), run_time=0.5)
        self.wait(0.8)

        # THE REVEAL: animate dots to final positions with color change
        final_pos = EMBEDDING_2D[199999]

        # Define color mapping for each character
        vowels = {'a', 'e', 'i', 'o', 'u'}
        freq_consonants = {'n', 'r', 'l', 's', 't'}
        boundary = {'.'}
        rare = {'q', 'x', 'z'}

        def get_final_color(ch):
            if ch in vowels:
                return VOWEL_COLOR
            elif ch in freq_consonants:
                return CONSONANT_COLOR
            elif ch in boundary:
                return YELLOW
            elif ch in rare:
                return GREY
            else:
                return WHITE

        # Build animations for the 3-second reveal
        reveal_anims = []
        label_anims = []
        for i in range(27):
            ch = ITOS[i]
            target = axes.c2p(final_pos[i][0], final_pos[i][1])
            final_color = get_final_color(ch)

            reveal_anims.append(
                dots[i].animate.move_to(target).set_color(final_color).set_opacity(1.0)
            )
            label_anims.append(
                labels[i].animate.move_to(
                    target + UP * 0.15 + RIGHT * 0.1
                ).set_color(final_color)
            )

        self.play(
            *reveal_anims,
            *label_anims,
            run_time=3.0,
            rate_func=smooth,
        )
        self.wait(1.5)

        # Fade out transition text
        self.play(FadeOut(after_text), run_time=0.3)

        # Highlight clusters one by one

        # 1) Vowels cluster
        vowel_indices = [i for i in range(27) if ITOS[i] in vowels]
        vowel_dots_pos = [dots[i].get_center() for i in vowel_indices]
        vowel_center = sum(vowel_dots_pos, ORIGIN) / len(vowel_dots_pos)

        # Calculate radius to enclose all vowel dots
        vowel_radius = max(
            [abs(complex(*(p - vowel_center)[:2])) for p in vowel_dots_pos]
        ) + 0.25
        vowel_circle = Circle(
            radius=vowel_radius,
            color=VOWEL_COLOR,
            stroke_width=2,
            fill_opacity=0.05,
        )
        vowel_circle.move_to(vowel_center)
        vowel_label = Text("vowels cluster together", font_size=18, color=VOWEL_COLOR)
        vowel_label.next_to(vowel_circle, DOWN, buff=0.15)

        self.play(Create(vowel_circle), FadeIn(vowel_label), run_time=0.8)
        self.wait(1.5)

        # 2) Frequent consonants
        cons_indices = [i for i in range(27) if ITOS[i] in freq_consonants]
        cons_dots_pos = [dots[i].get_center() for i in cons_indices]
        cons_center = sum(cons_dots_pos, ORIGIN) / len(cons_dots_pos)
        cons_radius = max(
            [abs(complex(*(p - cons_center)[:2])) for p in cons_dots_pos]
        ) + 0.25
        cons_circle = Circle(
            radius=cons_radius,
            color=CONSONANT_COLOR,
            stroke_width=2,
            fill_opacity=0.05,
        )
        cons_circle.move_to(cons_center)
        cons_label = Text(
            "frequent consonants group nearby", font_size=18, color=CONSONANT_COLOR
        )
        cons_label.next_to(cons_circle, UP, buff=0.15)

        self.play(Create(cons_circle), FadeIn(cons_label), run_time=0.8)
        self.wait(1.5)

        # 3) Boundary token "."
        dot_idx = 0  # "." is index 0
        boundary_pos = dots[dot_idx].get_center()
        boundary_arrow = Arrow(
            boundary_pos + RIGHT * 1.2 + UP * 0.5,
            boundary_pos + RIGHT * 0.15,
            color=YELLOW,
            stroke_width=2,
            max_tip_length_to_length_ratio=0.15,
        )
        boundary_label = Text(
            'boundary token "." stands apart', font_size=18, color=YELLOW
        )
        boundary_label.next_to(boundary_arrow.get_start(), UP, buff=0.1)

        self.play(GrowArrow(boundary_arrow), FadeIn(boundary_label), run_time=0.6)
        self.wait(1.0)

        # 4) Rare letters
        rare_indices = [i for i in range(27) if ITOS[i] in rare]
        if rare_indices:
            rare_label = Text(
                "rare letters pushed to the edge", font_size=18, color=GREY
            )
            rare_label.to_edge(DOWN, buff=0.3)
            self.play(FadeIn(rare_label), run_time=0.5)
            self.wait(1.0)
        else:
            rare_label = None

        self.wait(0.5)

        # Fade out cluster highlights
        fadeouts = [
            FadeOut(vowel_circle),
            FadeOut(vowel_label),
            FadeOut(cons_circle),
            FadeOut(cons_label),
            FadeOut(boundary_arrow),
            FadeOut(boundary_label),
        ]
        if rare_label is not None:
            fadeouts.append(FadeOut(rare_label))
        self.play(*fadeouts, run_time=0.6)
        self.wait(0.3)

        # AHA callout
        aha_text = Text(
            "Nobody told the network about vowels or consonants.\n"
            "It discovered this structure entirely from name data.",
            font_size=24,
            color=WHITE,
            line_spacing=1.3,
        )
        aha_text.to_edge(DOWN, buff=0.6)
        aha_box = SurroundingRectangle(
            aha_text,
            color=HIGHLIGHT_COLOR,
            fill_opacity=0.08,
            buff=0.25,
            corner_radius=0.12,
        )
        aha_group = VGroup(aha_box, aha_text)

        self.play(FadeIn(aha_group), run_time=0.8)
        self.play(Indicate(aha_group, color=HIGHLIGHT_COLOR), run_time=0.8)
        self.play(Indicate(aha_group, color=HIGHLIGHT_COLOR), run_time=0.8)
        self.wait(2.0)

        # Connection text
        self.play(FadeOut(aha_group), run_time=0.4)
        connection = Text(
            'This is what Bengio meant by\n"distributed representations."',
            font_size=24,
            color=HIGHLIGHT_COLOR,
            line_spacing=1.3,
        )
        connection.to_edge(DOWN, buff=0.6)
        self.play(FadeIn(connection), run_time=0.6)
        self.wait(2.0)

        # End
        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
