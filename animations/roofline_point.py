"""Two-ceiling communication roofline with a moving TP point and a moving FSDP point.

FSDP overlaps communication with compute: attainable TFLOP/s = min(989, ratio * 0.05 TB/s) on InfiniBand.
TP cannot overlap, so its time is compute + comm: attainable = 989 * rB / (rB + 989), with B = 0.45 TB/s
inside a node and 0.40 TB/s for a ring across nodes with 8 NICs. TP's ratio is 4.5h/(t-1), h = 8192.
"""

from manim import *
import numpy as np

BG = "#0f1117"
PEAK = 989.0
H = 8192
NV_BW, IB_BW, RING_BW = 0.45, 0.05, 0.40  # TB/s, so ratio * bw is TFLOP/s
LOG_PEAK = np.log10(PEAK)


def roof_log(lx: float, bw: float) -> float:
    return min(LOG_PEAK, lx + np.log10(bw))


def no_overlap_log(lx: float, bw: float) -> float:
    rate = 10 ** lx * bw
    return np.log10(PEAK * rate / (rate + PEAK))


def tp_ratio(t: float) -> float:
    return 4.5 * H / (t - 1)


class RooflinePoint(Scene):
    def construct(self):
        self.camera.background_color = BG
        axes = Axes(
            x_range=[3, 7, 1], y_range=[1, 3.2, 1], x_length=10, y_length=5.0, tips=False,
            axis_config={"color": GREY_B, "stroke_width": 2},
        ).shift(DOWN * 0.35 + RIGHT * 0.3)

        x_labels = VGroup(*[
            MathTex(rf"10^{k}", font_size=26).next_to(axes.c2p(k, 1), DOWN, buff=0.15) for k in range(3, 8)
        ])
        y_labels = VGroup(*[
            MathTex(label, font_size=26).next_to(axes.c2p(3, k), LEFT, buff=0.15)
            for k, label in ((1, "10"), (2, "100"), (3, "1000"))
        ])
        x_title = Text("FLOPs per byte sent", font_size=22).next_to(axes, DOWN, buff=0.55)
        y_title = Text("attainable TFLOP/s per GPU", font_size=22).rotate(PI / 2).next_to(axes, LEFT, buff=0.7)

        def roof(bw: float, color) -> VMobject:
            knee = LOG_PEAK - np.log10(bw)
            return Line(axes.c2p(3, roof_log(3, bw)), axes.c2p(knee, LOG_PEAK), color=color, stroke_width=5)

        nv_roof, ib_roof = roof(NV_BW, GREEN), roof(IB_BW, RED)
        peak_roof = Line(axes.c2p(LOG_PEAK - np.log10(NV_BW), LOG_PEAK), axes.c2p(7, LOG_PEAK), color=GREY_A, stroke_width=5)
        peak_label = Text("peak 989 TFLOP/s", font_size=20, color=GREY_A).next_to(axes.c2p(6.3, LOG_PEAK), UP, buff=0.12)
        knees = VGroup()
        for bw, color, txt in ((NV_BW, GREEN, "2,198"), (IB_BW, RED, "19,780")):
            knee = LOG_PEAK - np.log10(bw)
            line = DashedLine(axes.c2p(knee, 1), axes.c2p(knee, LOG_PEAK), color=color, stroke_width=2, dash_length=0.08)
            knees.add(line, Text(txt, font_size=18, color=color).next_to(axes.c2p(knee, 1), UP, buff=0.12).shift(RIGHT * 0.38))
        nv_label = Text("NVLink", font_size=22, color=GREEN).move_to(axes.c2p(3.17, 3.13))
        ib_label = Text("InfiniBand", font_size=22, color=RED).move_to(axes.c2p(3.75, 1.65)).rotate(0.42)

        # u = log2(t) for TP (1 -> 5 means t = 2 -> 32); w = log10(n_tok) for FSDP.
        u = ValueTracker(1.0)
        w = ValueTracker(np.log10(2048))

        no_overlap = DashedVMobject(
            ParametricFunction(lambda x: axes.c2p(x, no_overlap_log(x, NV_BW)), t_range=[3, 7], color=PURPLE_B, stroke_width=3),
            num_dashes=70,
        )
        no_overlap_label = Text("dashed: TP, which cannot overlap", font_size=20, color=PURPLE_A)

        def tp_point() -> np.ndarray:
            uu = u.get_value()
            lx = np.log10(tp_ratio(2 ** uu))
            # past t = 8 the ring spans two nodes: 1 hop in 8 now runs over InfiniBand (450 -> 400 GB/s)
            bw = NV_BW if uu <= 3 else NV_BW + (RING_BW - NV_BW) * min(1.0, uu - 3)
            return axes.c2p(lx, no_overlap_log(lx, bw))

        def fsdp_point() -> np.ndarray:
            lx = w.get_value()
            return axes.c2p(lx, roof_log(lx, IB_BW))

        tp_dot = always_redraw(lambda: Dot(tp_point(), radius=0.12, color=PURPLE_B))
        fsdp_dot = always_redraw(lambda: Dot(fsdp_point(), radius=0.12, color=BLUE))
        tp_tex = always_redraw(lambda: MathTex(r"\frac{4.5h}{t-1}", font_size=30, color=PURPLE_A)
                               .next_to(tp_dot, UL, buff=0.08).add_background_rectangle(color=BG, opacity=0.8))
        fsdp_tex = always_redraw(lambda: MathTex(r"\approx n_{\text{tok}}", font_size=30, color=BLUE_B)
                                 .next_to(fsdp_dot, DR, buff=0.08).add_background_rectangle(color=BG, opacity=0.8))

        def crossed_opacity() -> float:
            uu = u.get_value()
            return float(np.clip(1 - abs(uu - 3.6) / 0.6, 0, 1))

        flash = always_redraw(lambda: Text("crossed the node boundary", font_size=22, color=RED)
                              .next_to(axes.c2p(np.log10(tp_ratio(8)), 1.45), RIGHT, buff=0.2)
                              .set_opacity(crossed_opacity()))

        def readout() -> VGroup:
            t = 2 ** u.get_value()
            tp_pct = 100 * 10 ** (tp_point_log_y() - LOG_PEAK)
            n_tok = 10 ** w.get_value()
            fsdp_pct = 100 * min(1.0, n_tok * IB_BW / PEAK)
            return VGroup(
                Text(f"TP:   t = {t:2.0f}   {tp_pct:3.0f}% of peak", font_size=20, color=PURPLE_A),
                Text(f"FSDP: n_tok = {n_tok:7,.0f}   {fsdp_pct:3.0f}% of peak", font_size=20, color=BLUE_B),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).to_corner(UR, buff=0.35)

        def tp_point_log_y() -> float:
            return axes.p2c(tp_point())[1]

        title = Text("Communication roofline (H100)", font_size=30).to_corner(UL, buff=0.35)
        no_overlap_label.next_to(title, DOWN, aligned_edge=LEFT, buff=0.15)
        readout_mob = always_redraw(readout)

        self.add(axes, x_labels, y_labels, x_title, y_title, nv_roof, ib_roof, peak_roof, peak_label, knees, nv_label, ib_label,
                 no_overlap, no_overlap_label, title, tp_dot, fsdp_dot, tp_tex, fsdp_tex, flash, readout_mob)
        self.wait(0.4)
        self.play(u.animate.set_value(5.0), w.animate.set_value(np.log10(131072)), run_time=4, rate_func=smooth)
        self.wait(0.5)
        self.play(u.animate.set_value(1.0), w.animate.set_value(np.log10(2048)), run_time=4, rate_func=smooth)
        self.wait(0.3)
