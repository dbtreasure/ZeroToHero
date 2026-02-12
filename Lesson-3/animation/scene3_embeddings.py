import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    CHAR_COLOR,
    EMBED_COLOR,
    HIGHLIGHT_COLOR,
    LESSON2_COLOR,
    TITLE_COLOR,
)
from data import ITOS
from helpers import create_embedding_lookup_table, create_one_hot_row
from training_snapshots import EMBEDDING_SNAPSHOTS


class Scene3_Embeddings(Scene):
    """Embeddings: A Smarter Input (~55s)"""

    def construct(self):
        title = Text("Embeddings: A Smarter Input", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- Recall one-hot for "e" (index 5) from Lesson 2 ---
        lesson2_label = Text("Lesson 2", font_size=22, color=LESSON2_COLOR)

        onehot_row, onehot_cells = create_one_hot_row(5, cell_size=0.15)

        oh_label = MathTex(r"\text{one-hot}(\texttt{e})", font_size=24, color=LESSON2_COLOR)

        # Group the label + row together and center them
        onehot_group = VGroup(oh_label, onehot_row).arrange(RIGHT, buff=0.2)
        lesson2_label.next_to(title, DOWN, buff=0.35)
        onehot_group.next_to(lesson2_label, DOWN, buff=0.25)

        dim_label = Text("27 dimensions, mostly zeros", font_size=20, color=LESSON2_COLOR)
        dim_label.next_to(onehot_group, DOWN, buff=0.15)

        self.play(
            FadeIn(lesson2_label),
            FadeIn(onehot_group),
            run_time=0.8,
        )
        self.play(FadeIn(dim_label), run_time=0.4)
        self.wait(0.8)

        # --- Contrast: dense embedding vector ---
        contrast_text = Text(
            "What if each character had a dense,\ncompact representation?",
            font_size=22,
            color=WHITE,
        )
        contrast_text.next_to(dim_label, DOWN, buff=0.4)
        self.play(FadeIn(contrast_text, shift=UP * 0.15), run_time=0.6)
        self.wait(0.5)

        # Show a 10-dim embedding vector (colored cells)
        emb_vec = EMBEDDING_SNAPSHOTS[199999][5]  # "e" embedding
        embed_cells = VGroup()
        for val in emb_vec:
            intensity = min(abs(val) / 2.0, 1.0)
            if val > 0:
                color = interpolate_color(BLACK, EMBED_COLOR, intensity)
            else:
                color = interpolate_color(BLACK, RED_B, intensity)
            sq = Square(
                side_length=0.35,
                fill_color=color,
                fill_opacity=0.85,
                stroke_width=0.8,
                stroke_color=GREY_D,
            )
            embed_cells.add(sq)
        embed_cells.arrange(RIGHT, buff=0)

        emb_label = MathTex(r"\text{embed}(\texttt{e})", font_size=24, color=EMBED_COLOR)

        # Group label + cells and center
        emb_group = VGroup(emb_label, embed_cells).arrange(RIGHT, buff=0.2)
        emb_group.next_to(contrast_text, DOWN, buff=0.3)

        emb_dim = Text("10 dimensions, dense values", font_size=20, color=EMBED_COLOR)
        emb_dim.next_to(emb_group, DOWN, buff=0.15)

        self.play(
            FadeIn(emb_group),
            run_time=0.8,
        )
        self.play(FadeIn(emb_dim), run_time=0.4)
        self.wait(1.0)

        # --- Clear for embedding table ---
        self.play(
            FadeOut(lesson2_label), FadeOut(onehot_group),
            FadeOut(dim_label), FadeOut(contrast_text),
            FadeOut(emb_group), FadeOut(emb_dim),
            run_time=0.6,
        )

        # --- Full embedding table C ---
        C_matrix = EMBEDDING_SNAPSHOTS[199999]
        table, rows = create_embedding_lookup_table(C_matrix, cell_size=0.17)
        table.scale(0.8)
        table.move_to(ORIGIN + LEFT * 1.5)
        table.next_to(title, DOWN, buff=0.3).shift(LEFT * 1.0)

        c_label = MathTex(r"\mathbf{C}", font_size=34, color=EMBED_COLOR)
        c_dims = Text("27 x 10", font_size=16, color=GREY_B)
        c_label.next_to(table, UP, buff=0.1)
        c_dims.next_to(c_label, RIGHT, buff=0.15)

        self.play(FadeIn(table), FadeIn(c_label), FadeIn(c_dims), run_time=1.0)
        self.wait(0.8)

        # --- Animate lookup: highlight row 5 ("e") ---
        row5_cells = rows[5][1]  # the cells VGroup (not the label)
        highlight_e = SurroundingRectangle(
            rows[5], color=CHAR_COLOR, buff=0.02, stroke_width=2.5,
        )
        e_note = Text('"e" = row 5', font_size=18, color=CHAR_COLOR)
        e_note.next_to(table, RIGHT, buff=0.25).align_to(rows[5], UP)

        self.play(Create(highlight_e), FadeIn(e_note), run_time=0.5)
        self.wait(0.4)

        # Slide out row 5 as standalone vector
        row5_copy = row5_cells.copy()
        slide_target = table.get_right() + RIGHT * 1.5 + UP * 0.2
        self.play(
            row5_copy.animate.move_to(slide_target).scale(1.2),
            run_time=0.8,
        )
        self.wait(0.3)

        # --- Repeat for "m" (row 13) ---
        highlight_m = SurroundingRectangle(
            rows[13], color=CHAR_COLOR, buff=0.02, stroke_width=2.5,
        )
        m_note = Text('"m" = row 13', font_size=18, color=CHAR_COLOR)
        m_note.next_to(e_note, DOWN, buff=0.25)

        self.play(Create(highlight_m), FadeIn(m_note), run_time=0.5)

        row13_cells = rows[13][1]
        row13_copy = row13_cells.copy()
        slide_target_m = row5_copy.get_center() + DOWN * 0.5
        self.play(
            row13_copy.animate.move_to(slide_target_m).scale(1.2),
            run_time=0.8,
        )
        self.wait(0.5)

        # --- Clear for concatenation ---
        self.play(
            FadeOut(table), FadeOut(c_label), FadeOut(c_dims),
            FadeOut(highlight_e), FadeOut(highlight_m),
            FadeOut(e_note), FadeOut(m_note),
            FadeOut(row5_copy), FadeOut(row13_copy),
            run_time=0.6,
        )

        # --- Context (., e, m): look up 3 rows, concatenate ---
        ctx_label = Text("Context:  .  e  m", font_size=26, color=WHITE)
        ctx_label.next_to(title, DOWN, buff=0.5)
        self.play(FadeIn(ctx_label), run_time=0.4)

        # Show 3 individual 10-dim vectors
        indices = [0, 5, 13]
        char_names = [".", "e", "m"]
        vec_groups = VGroup()

        for idx, ch in zip(indices, char_names):
            row_vals = C_matrix[idx]
            cells = VGroup()
            for val in row_vals:
                intensity = min(abs(val) / 2.0, 1.0)
                if val > 0:
                    color = interpolate_color(BLACK, EMBED_COLOR, intensity)
                else:
                    color = interpolate_color(BLACK, RED_B, intensity)
                sq = Square(
                    side_length=0.22,
                    fill_color=color,
                    fill_opacity=0.85,
                    stroke_width=0.5,
                    stroke_color=GREY_D,
                )
                cells.add(sq)
            cells.arrange(RIGHT, buff=0)
            ch_label = Text(f"C[{ch}]", font_size=16, color=CHAR_COLOR)
            ch_label.next_to(cells, LEFT, buff=0.12)
            vec_groups.add(VGroup(ch_label, cells))

        vec_groups.arrange(DOWN, buff=0.15)
        vec_groups.next_to(ctx_label, DOWN, buff=0.35).shift(LEFT * 1.5)
        self.play(
            LaggedStart(*[FadeIn(vg) for vg in vec_groups], lag_ratio=0.3),
            run_time=1.0,
        )
        self.wait(0.3)

        # Animate concatenation: 3 x 10 -> 30-dim vector
        concat_arrow = Arrow(LEFT * 0.3, RIGHT * 0.3, color=WHITE, stroke_width=2)
        concat_arrow.next_to(vec_groups, RIGHT, buff=0.25)

        concat_cells = VGroup()
        for idx in indices:
            row_vals = C_matrix[idx]
            for val in row_vals:
                intensity = min(abs(val) / 2.0, 1.0)
                if val > 0:
                    color = interpolate_color(BLACK, EMBED_COLOR, intensity)
                else:
                    color = interpolate_color(BLACK, RED_B, intensity)
                sq = Square(
                    side_length=0.12,
                    fill_color=color,
                    fill_opacity=0.85,
                    stroke_width=0.3,
                    stroke_color=GREY_D,
                )
                concat_cells.add(sq)
        concat_cells.arrange(RIGHT, buff=0)
        concat_cells.next_to(concat_arrow, RIGHT, buff=0.2)

        brace = Brace(concat_cells, DOWN, buff=0.08)
        brace_label = Text("30 values", font_size=16, color=WHITE)
        brace_label.next_to(brace, DOWN, buff=0.08)

        self.play(GrowArrow(concat_arrow), run_time=0.3)
        self.play(FadeIn(concat_cells), run_time=0.6)
        self.play(GrowFromCenter(brace), FadeIn(brace_label), run_time=0.4)
        self.wait(0.5)

        # --- Equation ---
        self.play(
            FadeOut(ctx_label), FadeOut(vec_groups), FadeOut(concat_arrow),
            FadeOut(concat_cells), FadeOut(brace), FadeOut(brace_label),
            run_time=0.5,
        )

        eq1 = MathTex(
            r"\texttt{emb} = C[\text{context}]",
            font_size=34,
            color=WHITE,
        )
        eq2 = MathTex(
            r"x = \texttt{emb.view}(-1,\; 30)",
            font_size=34,
            color=WHITE,
        )
        eqs = VGroup(eq1, eq2).arrange(DOWN, buff=0.3)
        eqs.next_to(title, DOWN, buff=0.8)
        self.play(Write(eq1), run_time=0.6)
        self.play(Write(eq2), run_time=0.6)
        self.wait(0.8)

        # --- Key insight box ---
        insight = Text(
            "The table C is learned! The network decides\nwhat each character's vector should be.",
            font_size=24,
            color=HIGHLIGHT_COLOR,
        )
        insight.next_to(eqs, DOWN, buff=0.6)
        insight_box = SurroundingRectangle(
            insight, color=HIGHLIGHT_COLOR, buff=0.15, stroke_width=2,
            fill_color=HIGHLIGHT_COLOR, fill_opacity=0.08,
        )
        self.play(
            FadeIn(insight, shift=UP * 0.2),
            Create(insight_box),
            run_time=0.8,
        )
        self.play(
            Indicate(insight, color=WHITE, scale_factor=1.05),
            run_time=0.6,
        )
        self.wait(2.0)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
