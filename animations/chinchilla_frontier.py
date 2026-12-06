"""chinchilla-frontier: iso-compute line sweeping across iso-loss contours (Epoch fit)."""
from manim import *
import numpy as np

E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658
G = (ALPHA * A / (BETA * B)) ** (1 / (ALPHA + BETA))
X_RANGE, Y_RANGE = (8.5, 12.0), (10.0, 14.0)
LEVELS = [2.30, 2.20, 2.10, 2.05, 2.00, 1.95]
LEVEL_COLORS = color_gradient([YELLOW, GREEN, TEAL, BLUE, PURPLE], len(LEVELS))


def optimum(logC: float) -> tuple[float, float]:
    """Chinchilla closed form in log10 coordinates."""
    C6 = 10 ** logC / 6
    N = G * C6 ** (BETA / (ALPHA + BETA))
    return np.log10(N), np.log10(C6 / N)


def iso_loss_points(level: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(*X_RANGE, 800)
    gap = level - E - A * (10 ** xs) ** -ALPHA
    ok = gap > 0
    ys = np.full_like(xs, np.inf)
    ys[ok] = np.log10((B / gap[ok]) ** (1 / BETA))
    keep = (ys >= Y_RANGE[0]) & (ys <= Y_RANGE[1])
    return xs[keep], ys[keep]


class ChinchillaFrontier(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        axes = Axes(x_range=[*X_RANGE, 0.5], y_range=[*Y_RANGE, 1], x_length=7.6, y_length=5.6,
                    tips=False, axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22})
        axes.to_edge(DOWN, buff=0.7).shift(LEFT * 1.6)
        xl = MathTex(r"\log_{10} N", font_size=30).next_to(axes.x_axis, DOWN, buff=0.4)
        yl = axes.get_y_axis_label(MathTex(r"\log_{10} D", font_size=30).rotate(PI / 2), edge=LEFT, direction=LEFT, buff=0.4)

        contours = VGroup()
        for level, col in zip(LEVELS, LEVEL_COLORS):
            xs, ys = iso_loss_points(level)
            curve = axes.plot_line_graph(xs, ys, add_vertex_dots=False, line_color=col, stroke_width=3)
            lab = DecimalNumber(level, num_decimal_places=2, font_size=20, color=col)
            lab.next_to(axes.c2p(xs[-1], ys[-1]), RIGHT, buff=0.08)
            contours.add(curve, lab)

        ref = DashedLine(axes.c2p(X_RANGE[0], X_RANGE[0] + np.log10(20)), axes.c2p(X_RANGE[1], X_RANGE[1] + np.log10(20)),
                         color=RED, stroke_width=2, dash_length=0.12).set_opacity(0.7)
        ref_lab = MathTex("D = 20N", font_size=24, color=RED).next_to(ref.get_end(), RIGHT, buff=0.1)

        logC = ValueTracker(21.0)

        def compute_line():
            k = np.log10(10 ** logC.get_value() / 6)
            x0, x1 = max(X_RANGE[0], k - Y_RANGE[1]), min(X_RANGE[1], k - Y_RANGE[0])
            return DashedLine(axes.c2p(x0, k - x0), axes.c2p(x1, k - x1), color=WHITE, stroke_width=2.5, dash_length=0.1)

        line = always_redraw(compute_line)
        trail = always_redraw(lambda: axes.plot_line_graph(
            *zip(*[optimum(c) for c in np.linspace(21.0, max(21.001, logC.get_value()), 40)]),
            add_vertex_dots=False, line_color=RED, stroke_width=5).set_stroke(opacity=0.35))
        dot = always_redraw(lambda: Dot(axes.c2p(*optimum(logC.get_value())), color=RED, radius=0.09))

        eq = MathTex(r"\alpha A N^{-\alpha}", "=", r"\beta B D^{-\beta}", font_size=34)
        eq[0].set_color(BLUE)
        eq[2].set_color(ORANGE)
        caption = Text("tangency = compute-optimal", font_size=20, color=GREY_A)
        c_lab = MathTex(r"\log_{10} C =", font_size=30)
        c_val = DecimalNumber(21.0, num_decimal_places=1, font_size=30).add_updater(lambda m: m.set_value(logC.get_value()))
        r_lab = MathTex(r"D/N =", font_size=30)
        r_val = DecimalNumber(10 ** (optimum(21.0)[1] - optimum(21.0)[0]), num_decimal_places=1, font_size=30, color=RED).add_updater(
            lambda m: m.set_value(10 ** (optimum(logC.get_value())[1] - optimum(logC.get_value())[0])))
        c_row = VGroup(c_lab, c_val).arrange(RIGHT, buff=0.15)
        r_row = VGroup(r_lab, r_val).arrange(RIGHT, buff=0.15)
        c_val.add_updater(lambda m: m.next_to(c_lab, RIGHT, buff=0.15))
        r_val.add_updater(lambda m: m.next_to(r_lab, RIGHT, buff=0.15))
        panel = VGroup(eq, caption, c_row, r_row).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        panel.to_edge(RIGHT, buff=0.35).shift(UP * 0.2)

        self.add(axes, xl, yl, contours, ref, ref_lab, trail, line, dot, panel)
        self.wait(0.5)
        self.play(logC.animate.set_value(25.0), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
        self.play(logC.animate.set_value(21.0), run_time=3.5, rate_func=smooth)
