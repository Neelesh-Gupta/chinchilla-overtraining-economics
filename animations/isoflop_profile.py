"""isoflop-profile: fixed compute (Chinchilla's budget), slide along the possible N/D splits; loss traces a U (Epoch fit)."""
from manim import *
import numpy as np

E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658
C = 6 * 70e9 * 1.4e12          # Chinchilla's budget under C ~ 6ND (5.88e23 FLOPs)
K = np.log10(C / 6)            # iso-compute line: log D = K - log N
X0, X1 = 10.0, 11.6


def loss(logN: float) -> float:
    N = 10 ** logN
    return E + A * N ** -ALPHA + B * (C / 6 / N) ** -BETA


_xs = np.linspace(X0, X1, 400)
_ls = np.array([loss(x) for x in _xs])
L_MIN, L_MAX = 1.97, float(np.ceil(_ls.max() * 100) / 100) + 0.005
X_OPT = float(_xs[np.argmin(_ls)])


class IsoflopProfile(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        title = Text("Same compute, different splits", font_size=30).to_edge(UP, buff=0.3)
        budget = MathTex(r"6ND = 5.9\times 10^{23}\ \text{FLOPs}", font_size=26, color=GREY_A).next_to(title, DOWN, buff=0.15)

        left = Axes(x_range=[X0, X1, 0.4], y_range=[11.2, 13.2, 0.4], x_length=4.6, y_length=3.9, tips=False,
                    axis_config={"color": GREY_B, "include_numbers": True, "font_size": 18,
                                 "decimal_number_config": {"num_decimal_places": 1}})
        right = Axes(x_range=[X0, X1, 0.4], y_range=[L_MIN, L_MAX, 0.01], x_length=4.6, y_length=3.9, tips=False,
                     axis_config={"color": GREY_B, "include_numbers": True, "font_size": 18,
                                  "decimal_number_config": {"num_decimal_places": 2}},
                     x_axis_config={"decimal_number_config": {"num_decimal_places": 1}})
        VGroup(left, right).arrange(RIGHT, buff=1.4).to_edge(DOWN, buff=0.75).shift(RIGHT * 0.25)
        lx = MathTex(r"\log_{10} N", font_size=24).next_to(left.x_axis, DOWN, buff=0.35)
        ly = MathTex(r"\log_{10} D", font_size=24).rotate(PI / 2).next_to(left.y_axis, LEFT, buff=0.45)
        rx = MathTex(r"\log_{10} N", font_size=24).next_to(right.x_axis, DOWN, buff=0.35)
        ry = MathTex(r"\text{loss } L", font_size=24).rotate(PI / 2).next_to(right.y_axis, LEFT, buff=0.55)

        line = DashedLine(left.c2p(X0, K - X0), left.c2p(X1, K - X1), color=WHITE, stroke_width=2.5, dash_length=0.1)
        ref = DashedLine(left.c2p(X0, X0 + np.log10(20)), left.c2p(X1 - 0.35, X1 - 0.35 + np.log10(20)),
                         color=RED, stroke_width=1.5, dash_length=0.08).set_opacity(0.6)
        ref_lab = MathTex("D = 20N", font_size=20, color=RED).next_to(ref.get_end(), UP, buff=0.05)
        curve = right.plot_line_graph(_xs, _ls, add_vertex_dots=False, line_color=TEAL, stroke_width=4)

        def marker(logN, color, text, direction):
            d = Dot(right.c2p(logN, loss(logN)), color=color, radius=0.07)
            lab = Text(text, font_size=16, color=color).next_to(d, direction, buff=0.12)
            return VGroup(d, lab)

        chin = marker(np.log10(70e9), YELLOW, "Chinchilla 70B", DOWN)
        goph = marker(np.log10(280e9), ORANGE, "280B (Gopher's size)", UP + LEFT)

        x = ValueTracker(X0)
        dot_l = always_redraw(lambda: Dot(left.c2p(x.get_value(), K - x.get_value()), color=YELLOW, radius=0.09))
        dot_r = always_redraw(lambda: Dot(right.c2p(x.get_value(), loss(x.get_value())), color=WHITE, radius=0.08))

        def readout():
            n = 10 ** x.get_value()
            d = C / 6 / n
            rows = VGroup(
                Text(f"N = {n / 1e9:5.0f}B", font_size=18),
                Text(f"D = {d / 1e12:5.2f}T", font_size=18),
                Text(f"D/N = {d / n:6.1f}", font_size=18),
                Text(f"L = {loss(x.get_value()):.4f}", font_size=18, color=TEAL),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            return rows.next_to(left, UP, buff=0.1).align_to(left, LEFT).shift(RIGHT * 2.2)

        info = always_redraw(readout)

        self.add(title, budget, left, right, lx, ly, rx, ry, line, ref, ref_lab, curve, chin, goph, dot_l, dot_r, info)
        self.wait(0.4)
        self.play(x.animate.set_value(X1), run_time=4.6, rate_func=smooth)
        self.wait(0.4)
        self.play(x.animate.set_value(X0), run_time=4.6, rate_func=smooth)
