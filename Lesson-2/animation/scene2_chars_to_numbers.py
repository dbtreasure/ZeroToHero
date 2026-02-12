import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    CHAR_COLOR,
    HIGHLIGHT_COLOR,
    ONEHOT_ONE,
    TITLE_COLOR,
)
from data import (
    EMMA_CHARS,
    EMMA_INDICES,
)
from helpers import create_char_tile, create_one_hot_row


class Scene2_CharsToNumbers(Scene):
    """Characters to Numbers (~60s)"""

    def construct(self):
        title = Text("Characters to Numbers", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- stoi mapping table (subset) ---
        subset_chars = [".", "a", "b", "c", "d", "e", "...", "m", "...", "z"]
        subset_nums = ["0", "1", "2", "3", "4", "5", "...", "13", "...", "26"]

        mapping_entries = []
        for ch, num in zip(subset_chars, subset_nums):
            color = GREY_B if ch == "..." else WHITE
            entry = Text(f"{ch} \u2192 {num}", font_size=26, color=color)
            mapping_entries.append(entry)

        mapping_col1 = VGroup(*mapping_entries[:5]).arrange(DOWN, buff=0.15)
        mapping_col2 = VGroup(*mapping_entries[5:]).arrange(DOWN, buff=0.15)
        mapping_group = VGroup(mapping_col1, mapping_col2).arrange(RIGHT, buff=1.0)
        mapping_group.next_to(title, DOWN, buff=0.5)

        stoi_label = Text("stoi  (string-to-integer)", font_size=22, color=GREY_B)
        stoi_label.next_to(mapping_group, UP, buff=0.2)

        self.play(
            FadeIn(stoi_label),
            LaggedStart(*[FadeIn(e, shift=RIGHT * 0.1) for e in mapping_entries], lag_ratio=0.06),
            run_time=1.5,
        )
        self.wait(1.0)

        # --- Convert emma characters to numbers ---
        # Move mapping up and shrink
        self.play(
            VGroup(stoi_label, mapping_group).animate.scale(0.7).to_edge(LEFT, buff=0.3).shift(UP * 0.5),
            run_time=0.6,
        )

        # Character tiles
        char_tiles = [create_char_tile(ch, font_size=30, width=0.7, height=0.8) for ch in EMMA_CHARS]
        chars_row = VGroup(*char_tiles).arrange(RIGHT, buff=0.1)
        chars_row.move_to(RIGHT * 1.5 + UP * 0.3)

        self.play(
            LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in char_tiles], lag_ratio=0.06),
            run_time=0.8,
        )
        self.wait(0.3)

        # Number labels below each tile
        num_labels = []
        for idx, val in enumerate(EMMA_INDICES):
            nl = Text(str(val), font_size=26, color=HIGHLIGHT_COLOR)
            nl.next_to(char_tiles[idx], DOWN, buff=0.25)
            num_labels.append(nl)

        # Arrows from tiles to numbers
        arrows = []
        for idx in range(len(EMMA_CHARS)):
            arr = Arrow(
                char_tiles[idx].get_bottom(),
                num_labels[idx].get_top(),
                color=GREY_B, stroke_width=1.5, buff=0.05,
                max_tip_length_to_length_ratio=0.3,
            )
            arrows.append(arr)

        self.play(
            LaggedStart(
                *[AnimationGroup(GrowArrow(a), FadeIn(n, shift=DOWN * 0.1))
                  for a, n in zip(arrows, num_labels)],
                lag_ratio=0.1,
            ),
            run_time=1.5,
        )
        self.wait(1.0)

        # --- One-hot encoding ---
        # Fade out mapping table
        self.play(FadeOut(stoi_label), FadeOut(mapping_group), run_time=0.4)

        # Move char+number row up
        char_num_group = VGroup(*char_tiles, *arrows, *num_labels)
        self.play(char_num_group.animate.shift(UP * 1.0), run_time=0.4)

        # Explain one-hot
        onehot_title = Text("One-Hot Encoding", font_size=32, color=WHITE)
        onehot_title.move_to(DOWN * 0.3)
        self.play(FadeIn(onehot_title), run_time=0.4)
        self.wait(0.3)

        explain = Text(
            'index 5 ("e") \u2192 27 values, all 0 except position 5 = 1',
            font_size=22, color=GREY_B,
        )
        explain.next_to(onehot_title, DOWN, buff=0.3)
        self.play(FadeIn(explain), run_time=0.4)
        self.wait(0.5)

        # Show one-hot for 'e' (index 5)
        oh_cell_size = 0.22
        onehot_e, cells_e = create_one_hot_row(5, cell_size=oh_cell_size)
        onehot_e.next_to(explain, DOWN, buff=0.4)

        e_label = Text("e", font_size=26, color=CHAR_COLOR)
        e_label.next_to(onehot_e, LEFT, buff=0.3)

        idx_label = Text("5", font_size=20, color=ONEHOT_ONE)
        idx_label.next_to(cells_e[5], DOWN, buff=0.15)

        # Dimension annotation
        dim_brace = Brace(onehot_e, DOWN, color=GREY_B)
        dim_label = Text("27 values", font_size=20, color=GREY_B)
        dim_label.next_to(dim_brace, DOWN, buff=0.1)

        self.play(
            FadeIn(e_label),
            LaggedStart(*[FadeIn(c, shift=UP * 0.05) for c in cells_e], lag_ratio=0.02),
            run_time=1.0,
        )
        self.play(FadeIn(idx_label), run_time=0.3)
        self.play(GrowFromCenter(dim_brace), FadeIn(dim_label), run_time=0.5)
        self.wait(1.0)

        # Show one-hot for 'm' (index 13)
        onehot_m, cells_m = create_one_hot_row(13, cell_size=oh_cell_size)
        onehot_m.next_to(onehot_e, DOWN, buff=0.5)

        m_label = Text("m", font_size=26, color=CHAR_COLOR)
        m_label.next_to(onehot_m, LEFT, buff=0.3)

        idx_label_m = Text("13", font_size=20, color=ONEHOT_ONE)
        idx_label_m.next_to(cells_m[13], DOWN, buff=0.15)

        # Fade out dimension brace before showing second example
        self.play(FadeOut(dim_brace), FadeOut(dim_label), run_time=0.3)

        self.play(
            FadeIn(m_label),
            LaggedStart(*[FadeIn(c, shift=UP * 0.05) for c in cells_m], lag_ratio=0.02),
            run_time=1.0,
        )
        self.play(FadeIn(idx_label_m), run_time=0.3)

        # Sparsity callout
        sparsity_note = Text("mostly zeros — very sparse!", font_size=22, color=GREY_B)
        sparsity_note.next_to(onehot_m, DOWN, buff=0.4)
        self.play(FadeIn(sparsity_note, shift=UP * 0.1), run_time=0.5)
        self.wait(0.3)

        # Flash the two "1" cells to emphasize sparsity
        self.play(
            Indicate(cells_e[5], color=ONEHOT_ONE, scale_factor=2.0),
            Indicate(cells_m[13], color=ONEHOT_ONE, scale_factor=2.0),
            run_time=0.8,
        )
        self.play(
            Flash(cells_e[5], color=ONEHOT_ONE, flash_radius=0.25, num_lines=8),
            Flash(cells_m[13], color=ONEHOT_ONE, flash_radius=0.25, num_lines=8),
            run_time=0.5,
        )
        self.wait(1.5)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
