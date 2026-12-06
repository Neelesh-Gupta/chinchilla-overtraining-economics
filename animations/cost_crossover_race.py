"""cost-crossover-race: cumulative lifecycle cost, Chinchilla 29.4B vs equal-loss overtrained 8B."""
from manim import *
import numpy as np

COST_RATIO, TRAFFIC, TRAIN_CH = 5.0, 1e11, 1.0e23
N_CH, N_OT, TRAIN_OT = 29.4e9, 8e9, 3.40  # training costs in units of the Chinchilla training bill
SLOPE_CH = COST_RATIO * 2 * N_CH * TRAFFIC / TRAIN_CH   # cost per day, normalised
SLOPE_OT = COST_RATIO * 2 * N_OT * TRAFFIC / TRAIN_CH
DAY_CROSS = (TRAIN_OT - 1.0) / (SLOPE_CH - SLOPE_OT)


def cost_ch(d: float) -> float:
    return 1.0 + SLOPE_CH * d


def cost_ot(d: float) -> float:
    return TRAIN_OT + SLOPE_OT * d


class CostCrossoverRace(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        axes = Axes(x_range=[0, 60, 10], y_range=[0, 20, 5], x_length=8.2, y_length=5.0, tips=False,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22})
        axes.to_edge(LEFT, buff=0.9).shift(UP * 0.35)
        xl = Text("days of serving", font_size=22).next_to(axes.x_axis, DOWN, buff=0.45)
        yl = Text("cost / Chinchilla training cost", font_size=20).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.45)
        caption = MathTex(r"c_{\text{inf}}/c_{\text{tr}} = 5,\;\; 10^{11}\ \text{tokens/day (illustrative)}",
                          font_size=26, color=GREY_B).to_edge(DOWN, buff=0.15)

        day = ValueTracker(0.0)
        start_ch = Dot(axes.c2p(0, cost_ch(0)), color=BLUE, radius=0.07)
        start_ot = Dot(axes.c2p(0, cost_ot(0)), color=ORANGE, radius=0.07)
        train_lab = Text("train once", font_size=18, color=GREY_A).next_to(start_ot, UR, buff=0.08)

        def segment(f, color):
            d = max(day.get_value(), 1e-3)
            return Line(axes.c2p(0, f(0)), axes.c2p(d, f(d)), color=color, stroke_width=5)

        line_ch = always_redraw(lambda: segment(cost_ch, BLUE))
        line_ot = always_redraw(lambda: segment(cost_ot, ORANGE))
        lab_ch = always_redraw(lambda: Text("Chinchilla 29.4B", font_size=20, color=BLUE).next_to(
            axes.c2p(max(day.get_value(), 1e-3), cost_ch(max(day.get_value(), 1e-3))), UP + LEFT, buff=0.1)
            .set_opacity(float(np.clip((day.get_value() - 16) / 4, 0, 1))))
        # Fixed anchor under the orange line at day 46, faded in once the line has passed it (no overlap with "train once").
        lab_ot = Text("overtrained 8B (same loss)", font_size=20, color=ORANGE).next_to(
            axes.c2p(46, cost_ot(46)), DOWN, buff=0.35)
        lab_ot.add_updater(lambda m: m.set_opacity(float(np.clip((day.get_value() - 47) / 4, 0, 1))))
        lab_ot.set_opacity(0.0)

        def savings():
            d = day.get_value()
            if d <= DAY_CROSS + 0.05:
                return VMobject()
            pts = [axes.c2p(DAY_CROSS, cost_ch(DAY_CROSS)), axes.c2p(d, cost_ch(d)), axes.c2p(d, cost_ot(d))]
            return Polygon(*pts, stroke_width=0, fill_color=GREEN, fill_opacity=0.22)

        shade = always_redraw(savings)
        save_lab = Text("savings", font_size=20, color=GREEN).move_to(axes.c2p(50, 11.5))
        save_lab.add_updater(lambda m: m.set_opacity(1.0 if day.get_value() > 45 else 0.0))

        vline = DashedLine(axes.c2p(DAY_CROSS, 0), axes.c2p(DAY_CROSS, 20), color=GREY_B, stroke_width=2, dash_length=0.1)
        vlab = Text(f"breakeven: day {DAY_CROSS:.0f}", font_size=20, color=GREY_A).next_to(vline.get_end(), RIGHT, buff=0.1).shift(DOWN * 0.2)
        formula = MathTex(r"D_{\text{breakeven}} = \frac{6ND - 6N_{\text{ch}}D_{\text{ch}}}{c \cdot 2(N_{\text{ch}} - N)}",
                          font_size=28).to_corner(UR, buff=0.35)
        for m in (vline, vlab, formula):
            m.add_updater(lambda mob: mob.set_opacity(1.0 if day.get_value() >= DAY_CROSS else 0.0))
            m.set_opacity(0.0)
        save_lab.set_opacity(0.0)

        self.add(axes, xl, yl, caption, shade, line_ch, line_ot, start_ch, start_ot, train_lab,
                 lab_ch, lab_ot, vline, vlab, formula, save_lab)
        self.wait(0.5)
        self.play(day.animate.set_value(60.0), run_time=7, rate_func=linear)
        self.wait(1.0)
        self.play(day.animate.set_value(0.0), run_time=1.0, rate_func=smooth)
