"""scaling-law-extrapolation: small runs -> straight-line fit in log-log -> extrapolated prediction (Epoch fit)."""
from manim import *
import numpy as np

E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658
G = (ALPHA * A / (BETA * B)) ** (1 / (ALPHA + BETA))


def reducible(logC: float) -> float:
    """L*(C) - E for the compute-optimal model; an exact power law in C with gamma = alpha*beta/(alpha+beta)."""
    C6 = 10 ** logC / 6
    N = G * C6 ** (BETA / (ALPHA + BETA))
    D = C6 / N
    return A * N ** -ALPHA + B * D ** -BETA


SMALL = np.arange(18.0, 21.01, 0.5)  # seven cheap runs
TARGET = 23.0
Y0 = -1.0  # plotted y = log10(L - E) - Y0, so the x-axis sits at L - E = 0.1


def y(logC: float) -> float:
    return float(np.log10(reducible(logC)) - Y0)


class ScalingLawExtrapolation(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        axes = Axes(x_range=[18, 24, 1], y_range=[0, 1.4, 0.2], x_length=8.0, y_length=5.0, tips=False,
                    axis_config={"color": GREY_B, "font_size": 22},
                    x_axis_config={"include_numbers": True}, y_axis_config={"include_ticks": False})
        axes.to_edge(LEFT, buff=0.9).shift(DOWN * 0.25)
        # y tick labels shown as real values of L - E (axis itself is log10)
        yticks = VGroup()
        for v in [0.1, 0.2, 0.5, 1.0, 2.0]:
            p = axes.c2p(18, np.log10(v) - Y0)
            tick = Line(p + LEFT * 0.08, p + RIGHT * 0.08, color=GREY_B, stroke_width=2)
            lab = Text(f"{v:g}", font_size=18, color=GREY_B).next_to(tick, LEFT, buff=0.1)
            yticks.add(tick, lab)
        xl = MathTex(r"\log_{10} C \;\text{(training FLOPs)}", font_size=26).next_to(axes.x_axis, DOWN, buff=0.4)
        yl = MathTex(r"L - E \;\text{(log scale)}", font_size=26).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.55)

        eq = MathTex(r"L(C) = E + k\,C^{-\gamma}", font_size=34).to_corner(UR, buff=0.5)
        gam = MathTex(r"\gamma \approx 0.178", font_size=28, color=YELLOW).next_to(eq, DOWN, aligned_edge=LEFT, buff=0.2)
        note = Text("illustrative points from the Epoch fit", font_size=16, color=GREY_B).to_corner(DR, buff=0.25)

        t = ValueTracker(0.0)  # 0..0.45 dots appear, 0.45..0.65 fit drawn, 0.65..1 extrapolation

        dots = VGroup(*[Dot(axes.c2p(c, y(c)), color=TEAL, radius=0.07) for c in SMALL])
        for i, d in enumerate(dots):
            d.add_updater(lambda m, i=i: m.set_opacity(float(np.clip((t.get_value() - 0.06 * i) / 0.05, 0, 1))))
        small_lab = Text("small runs", font_size=20, color=TEAL).next_to(axes.c2p(19.0, y(19.0)), UP + RIGHT, buff=0.2)
        small_lab.add_updater(lambda m: m.set_opacity(float(np.clip((t.get_value() - 0.2) / 0.1, 0, 1))))

        def fit_line():
            f = float(np.clip((t.get_value() - 0.45) / 0.2, 0, 1))
            x1 = 18.0 + 3.0 * max(f, 1e-3)
            return Line(axes.c2p(18.0, y(18.0)), axes.c2p(x1, y(x1)),
                        color=YELLOW, stroke_width=4).set_opacity(1.0 if f > 0 else 0.0)

        def extrap_line():
            f = float(np.clip((t.get_value() - 0.65) / 0.25, 0, 1))
            x1 = 21.0 + 3.0 * max(f, 1e-3)
            return DashedLine(axes.c2p(21.0, y(21.0)), axes.c2p(x1, y(x1)),
                              color=YELLOW, stroke_width=4, dash_length=0.12).set_opacity(1.0 if f > 0 else 0.0)

        fit = always_redraw(fit_line)
        ext = always_redraw(extrap_line)
        star = Star(n=5, outer_radius=0.17, color=ORANGE, fill_opacity=1).move_to(axes.c2p(TARGET, y(TARGET)))
        star.add_updater(lambda m: m.set_opacity(float(np.clip((t.get_value() - 0.85) / 0.08, 0, 1))))
        star_lab = Text("predicted large run", font_size=20, color=ORANGE).next_to(star, UP + RIGHT, buff=0.12).shift(LEFT * 0.6)
        star_lab.add_updater(lambda m: m.set_opacity(float(np.clip((t.get_value() - 0.88) / 0.08, 0, 1))))
        for m in (*dots, small_lab, star, star_lab):
            m.set_opacity(0.0)

        self.add(axes, yticks, xl, yl, eq, gam, note, fit, ext, dots, small_lab, star, star_lab)
        self.wait(0.3)
        self.play(t.animate.set_value(1.0), run_time=6.5, rate_func=linear)
        self.wait(1.2)
        self.play(t.animate.set_value(0.0), run_time=1.0, rate_func=smooth)
