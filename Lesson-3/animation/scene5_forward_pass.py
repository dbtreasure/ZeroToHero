import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from manim import *

from colors import (
    CHAR_COLOR,
    EMBED_COLOR,
    HIDDEN_COLOR,
    HIGHLIGHT_COLOR,
    LOSS_COLOR,
    TITLE_COLOR,
)
from data import (
    FORWARD_PASS_EXAMPLE,
    TRAINED_PROBS,
)
from helpers import create_char_tile, create_prob_bar_chart


class Scene5_ForwardPass(Scene):
    """Data Flows Through (~55s)"""

    def construct(self):
        title = Text("Data Flows Through", font_size=42, color=TITLE_COLOR)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # --- Context: (., ., e) predicting "m" in "emma" ---
        context_label = Text(
            'Context: (., ., e)  →  predict "m" in "emma"',
            font_size=24,
            color=GREY_B,
        )
        context_label.next_to(title, DOWN, buff=0.4)
        self.play(FadeIn(context_label), run_time=0.5)

        # Show the 3 context tiles
        tiles = VGroup(
            create_char_tile(".", font_size=30, width=0.6, height=0.7),
            create_char_tile(".", font_size=30, width=0.6, height=0.7),
            create_char_tile("e", font_size=30, width=0.6, height=0.7),
        )
        tiles.arrange(RIGHT, buff=0.15)
        tiles.next_to(context_label, DOWN, buff=0.4)
        self.play(
            LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in tiles], lag_ratio=0.15),
            run_time=0.6,
        )
        self.wait(0.3)

        # ============================================================
        # Step 1: Embedding lookup
        # ============================================================
        step1 = Text("Step 1: Embedding Lookup", font_size=26, color=EMBED_COLOR)
        step1.next_to(tiles, DOWN, buff=0.5)
        self.play(FadeIn(step1), run_time=0.3)

        # Show the 3 embedding vectors (shortened display)
        emb_vecs = FORWARD_PASS_EXAMPLE["embedding_vectors"]
        vec_texts = []
        vec_labels = ["C[0]", "C[0]", "C[5]"]
        for i, (label, vec) in enumerate(zip(vec_labels, emb_vecs)):
            # Show first 4 and last value with ellipsis
            vals = f"[{vec[0]:+.2f}, {vec[1]:+.2f}, {vec[2]:+.2f}, ... {vec[9]:+.2f}]"
            txt = Text(f"{label} = {vals}", font_size=14, color=EMBED_COLOR)
            vec_texts.append(txt)

        vec_group = VGroup(*vec_texts).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        vec_group.next_to(step1, DOWN, buff=0.2)

        self.play(
            LaggedStart(*[FadeIn(v, shift=RIGHT * 0.1) for v in vec_texts], lag_ratio=0.15),
            run_time=0.6,
        )
        self.wait(0.3)

        # Concatenation arrow + result
        concat_label = Text("concat → 30-dim input", font_size=18, color=WHITE)
        concat_label.next_to(vec_group, DOWN, buff=0.2)

        concat_eq = MathTex(
            r"\text{emb} = C[\text{context}] \quad \rightarrow \quad x = \text{emb.view}(-1, 30)",
            font_size=24,
            color=WHITE,
        )
        concat_eq.next_to(concat_label, DOWN, buff=0.15)

        self.play(FadeIn(concat_label), run_time=0.3)
        self.play(Write(concat_eq), run_time=0.5)
        self.wait(0.5)

        # Clear step 1 details
        self.play(
            FadeOut(step1), FadeOut(vec_group), FadeOut(concat_label), FadeOut(concat_eq),
            run_time=0.4,
        )

        # ============================================================
        # Step 2: Hidden layer
        # ============================================================
        step2 = Text("Step 2: Hidden Layer", font_size=26, color=HIDDEN_COLOR)
        step2.next_to(tiles, DOWN, buff=0.5)
        self.play(FadeIn(step2), run_time=0.3)

        hidden_eq = MathTex(
            r"h = \tanh(\text{emb} \cdot W_1 + b_1)",
            font_size=30,
            color=WHITE,
        )
        hidden_eq.next_to(step2, DOWN, buff=0.3)
        self.play(Write(hidden_eq), run_time=0.6)

        # Show sample hidden values
        h_sample = FORWARD_PASS_EXAMPLE["hidden_sample"]
        h_vals_str = ", ".join(f"{v:+.3f}" for v in h_sample[:6])
        h_text = Text(
            f"h = [{h_vals_str}, ...]",
            font_size=16,
            color=HIDDEN_COLOR,
        )
        h_text.next_to(hidden_eq, DOWN, buff=0.25)

        h_note = Text(
            "200 values, all between -1 and 1 (tanh output)",
            font_size=18,
            color=GREY_B,
        )
        h_note.next_to(h_text, DOWN, buff=0.15)

        self.play(FadeIn(h_text), run_time=0.4)
        self.play(FadeIn(h_note), run_time=0.3)
        self.wait(0.5)

        # Clear step 2
        self.play(
            FadeOut(step2), FadeOut(hidden_eq), FadeOut(h_text), FadeOut(h_note),
            run_time=0.4,
        )

        # ============================================================
        # Step 3: Output logits
        # ============================================================
        step3 = Text("Step 3: Output Logits", font_size=26, color=BLUE_B)
        step3.next_to(tiles, DOWN, buff=0.5)
        self.play(FadeIn(step3), run_time=0.3)

        logits_eq = MathTex(
            r"\text{logits} = h \cdot W_2 + b_2 \quad \rightarrow \quad 27 \text{ values}",
            font_size=28,
            color=WHITE,
        )
        logits_eq.next_to(step3, DOWN, buff=0.3)
        self.play(Write(logits_eq), run_time=0.5)
        self.wait(0.4)

        # ============================================================
        # Step 4: Softmax → bar chart
        # ============================================================
        step4 = Text("Step 4: Softmax → Probabilities", font_size=26, color=HIGHLIGHT_COLOR)
        step4.next_to(logits_eq, DOWN, buff=0.3)
        self.play(FadeIn(step4), run_time=0.3)
        self.wait(0.3)

        # Clear equations for chart
        self.play(
            FadeOut(tiles), FadeOut(context_label),
            FadeOut(step3), FadeOut(logits_eq), FadeOut(step4),
            run_time=0.4,
        )

        # Bar chart of P(next | ., ., e)
        probs_data = TRAINED_PROBS["..e"]
        chart, chart_title = create_prob_bar_chart(probs_data, "., ., e")
        chart_group = VGroup(chart, chart_title)
        chart_group.next_to(title, DOWN, buff=0.5)

        # Scale to fit
        if chart_group.width > 12:
            chart_group.scale(12 / chart_group.width)

        self.play(FadeIn(chart_group), run_time=0.8)
        self.wait(0.5)

        # Highlight "m" bar (second bar — index 1 in the sorted probs)
        # Find m's index in the bar chart
        m_idx = None
        for i, (ch, _) in enumerate(probs_data[:10]):
            if ch == "m":
                m_idx = i
                break

        if m_idx is not None:
            m_bar = chart.bars[m_idx]
            m_highlight = SurroundingRectangle(
                m_bar, color=CHAR_COLOR, buff=0.05, stroke_width=2,
            )
            m_label = Text(
                f'"m" = {FORWARD_PASS_EXAMPLE["target_prob"]:.4f}',
                font_size=20,
                color=CHAR_COLOR,
            )
            m_label.next_to(m_highlight, UP, buff=0.15)
            self.play(Create(m_highlight), FadeIn(m_label), run_time=0.5)
            self.wait(0.3)

        # Loss value
        loss_val = FORWARD_PASS_EXAMPLE["target_loss"]
        loss_text = MathTex(
            rf"\text{{loss}} = -\log(P(\text{{m}})) = {loss_val:.4f}",
            font_size=28,
            color=LOSS_COLOR,
        )
        loss_text.next_to(chart, DOWN, buff=0.4)
        self.play(Write(loss_text), run_time=0.5)
        self.wait(0.5)

        # Key insight
        insight = Text(
            "One forward pass:\nlookup → multiply → squash → normalize → predict",
            font_size=22,
            color=HIGHLIGHT_COLOR,
            line_spacing=1.2,
        )
        insight.next_to(loss_text, DOWN, buff=0.3)
        insight_box = SurroundingRectangle(
            insight, color=HIGHLIGHT_COLOR, buff=0.12, stroke_width=2,
            fill_color=HIGHLIGHT_COLOR, fill_opacity=0.08,
        )
        self.play(
            FadeIn(insight, shift=UP * 0.15),
            Create(insight_box),
            run_time=0.6,
        )
        self.play(
            Indicate(insight, color=WHITE, scale_factor=1.03),
            run_time=0.5,
        )
        self.wait(1.5)

        self.play(*[FadeOut(mob) for mob in self.mobjects], run_time=0.8)
