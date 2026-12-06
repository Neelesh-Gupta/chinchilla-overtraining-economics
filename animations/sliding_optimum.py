"""sliding-optimum: lifecycle iso-cost curve steepens with D_inf; tangency slides along a fixed iso-loss curve."""
from manim import *
import numpy as np

E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658
L0 = 2.0349
X_RANGE, Y_RANGE = (9.6, 10.8), (11.0, 14.0)
LOG20 = np.log10(20)

# Precompute the iso-loss curve and the lifecycle optimum for a grid of log10(D_inf).
_xs = np.linspace(np.log10((A / (L0 - E)) ** (1 / ALPHA)) + 1e-4, 11.0, 6000)
_ds = (B / (L0 - E - A * (10 ** _xs) ** -ALPHA)) ** (1 / BETA)
_ys = np.log10(_ds)
_DINF_GRID = np.linspace(9.0, 15.0, 241)
_OPT = []
for ld in _DINF_GRID:
    d_inf = 0.0 if ld <= 9.0 else 10 ** ld
    i = np.argmin(6 * 10 ** _xs * _ds + 2 * 10 ** _xs * d_inf)
    _OPT.append((_xs[i], _ys[i]))
_OPT = np.array(_OPT)


def optimum(log_dinf: float) -> tuple[float, float]:
    """Interpolated tangency point (log10 N*, log10 D*) for a given log10 D_inf (9 means D_inf ~ 0)."""
    return float(np.interp(log_dinf, _DINF_GRID, _OPT[:, 0])), float(np.interp(log_dinf, _DINF_GRID, _OPT[:, 1]))


class SlidingOptimum(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        axes = Axes(x_range=[*X_RANGE, 0.2], y_range=[*Y_RANGE, 0.5], x_length=7.0, y_length=5.4, tips=False,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22,
                                 "decimal_number_config": {"num_decimal_places": 1}})
        axes.to_edge(DOWN, buff=0.7).to_edge(LEFT, buff=0.9)
        xl = MathTex(r"\log_{10} N", font_size=30).next_to(axes.x_axis, DOWN, buff=0.4)
        yl = MathTex(r"\log_{10} D_{\text{tr}}", font_size=30).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.45)

        # Overtrained region: above D = 20N inside the axes.
        corners = [axes.c2p(Y_RANGE[0] - LOG20, Y_RANGE[0]), axes.c2p(X_RANGE[1], X_RANGE[1] + LOG20),
                   axes.c2p(X_RANGE[1], Y_RANGE[1]), axes.c2p(X_RANGE[0], Y_RANGE[1]), axes.c2p(X_RANGE[0], Y_RANGE[0])]
        region = Polygon(*corners, stroke_width=0, fill_color=ORANGE, fill_opacity=0.10)
        region_lab = Text("overtrained", font_size=22, color=ORANGE).move_to(axes.c2p(10.55, 13.7))
        ref = DashedLine(corners[0], corners[1], color=RED, stroke_width=2, dash_length=0.12)
        ref_lab = MathTex("D = 20N", font_size=24, color=RED).next_to(corners[1], UP, buff=0.1).shift(LEFT * 0.35)

        keep = (_xs >= X_RANGE[0]) & (_ys <= Y_RANGE[1]) & (_xs <= X_RANGE[1])
        loss_curve = axes.plot_line_graph(_xs[keep], _ys[keep], add_vertex_dots=False, line_color=TEAL, stroke_width=4)
        loss_lab = MathTex(r"L_0 = 2.035", font_size=26, color=TEAL).next_to(axes.c2p(10.75, 11.05), UP + LEFT, buff=0.05)

        t = ValueTracker(9.0)

        def cost_curve():
            ld = t.get_value()
            xo, yo = optimum(ld)
            d_inf = 0.0 if ld <= 9.0 else 10 ** ld
            N0, D0 = 10 ** xo, 10 ** yo
            K = 6 * N0 * D0 + 2 * N0 * d_inf
            xs = np.linspace(*X_RANGE, 300)
            Ns = 10 ** xs
            Ds = (K - 2 * Ns * d_inf) / (6 * Ns)
            ok = Ds > 0
            ys = np.where(ok, np.log10(np.where(ok, Ds, 1.0)), np.inf)
            m = ok & (ys >= Y_RANGE[0]) & (ys <= Y_RANGE[1])
            return axes.plot_line_graph(xs[m], ys[m], add_vertex_dots=False, line_color=YELLOW, stroke_width=3)

        cost = always_redraw(cost_curve)
        dot = always_redraw(lambda: Dot(axes.c2p(*optimum(t.get_value())), color=YELLOW, radius=0.1))

        eq = MathTex(r"\frac{\alpha A N^{-\alpha}}{\beta B D_{\text{tr}}^{-\beta}}", "=",
                     r"1 + \frac{D_{\text{inf}}}{3 D_{\text{tr}}}", font_size=32)
        eq[2].set_color(YELLOW)
        d_lab = MathTex(r"\log_{10} D_{\text{inf}} =", font_size=28)
        d_val = DecimalNumber(9.0, num_decimal_places=1, font_size=28)
        d_val.add_updater(lambda m: m.set_value(t.get_value()).next_to(d_lab, RIGHT, buff=0.15))
        n_lab = MathTex(r"N^* =", font_size=28)
        n_val = DecimalNumber(10 ** optimum(9.0)[0] / 1e9, num_decimal_places=1, unit="B", font_size=28, color=YELLOW)
        n_val.add_updater(lambda m: m.set_value(10 ** optimum(t.get_value())[0] / 1e9).next_to(n_lab, RIGHT, buff=0.15))
        r_lab = MathTex(r"D/N =", font_size=28)
        r_val = Integer(round(10 ** (optimum(9.0)[1] - optimum(9.0)[0])), font_size=28, color=ORANGE)
        r_val.add_updater(lambda m: m.set_value(round(10 ** (optimum(t.get_value())[1] - optimum(t.get_value())[0])))
                          .next_to(r_lab, RIGHT, buff=0.15))
        note = Text("(9.0 means no serving)", font_size=16, color=GREY_B)
        rows = VGroup(VGroup(d_lab, d_val).arrange(RIGHT, buff=0.15), note,
                      VGroup(n_lab, n_val).arrange(RIGHT, buff=0.15),
                      VGroup(r_lab, r_val).arrange(RIGHT, buff=0.15))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        panel = VGroup(eq, rows).arrange(DOWN, aligned_edge=LEFT, buff=0.5).to_edge(RIGHT, buff=0.3).shift(UP * 0.4)

        self.add(axes, xl, yl, region, region_lab, ref, ref_lab, loss_curve, loss_lab, cost, dot, panel)
        self.wait(0.5)
        self.play(t.animate.set_value(15.0), run_time=4.5, rate_func=smooth)
        self.wait(0.5)
        self.play(t.animate.set_value(9.0), run_time=4.5, rate_func=smooth)
