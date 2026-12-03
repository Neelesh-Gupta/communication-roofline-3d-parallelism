"""Pipeline bubble: 1F1B (v = 1) then interleaved 1F1B (v = 2) filling a p x time Gantt grid.

Block timings come from the same schedule orders and as-soon-as-possible simulator as cells 6-7
of the post (p = 4, m = 8, forward = 1 unit, backward = 2 units, both divided by v).
"""

from dataclasses import dataclass

from manim import *
import numpy as np

BG = "#0f1117"
P, M = 4, 8
T_MAX = 33.0
X0, SX = -5.3, 10.9 / T_MAX  # time -> x
ROW_Y = [1.25, 0.4, -0.45, -1.3]
ROW_H = 0.66
COLORS = {("F", 0): BLUE_D, ("F", 1): BLUE_B, ("B", 0): ORANGE, ("B", 1): "#F2BE95"}
SWEEP = 3.6


@dataclass(frozen=True)
class Op:
    kind: str
    mb: int
    chunk: int


def one_f_one_b_order(p: int, m: int, d: int) -> list[Op]:
    warm = min(p - d - 1, m)
    ops = [Op("F", j, 0) for j in range(warm)]
    f, b = warm, 0
    while f < m:
        ops += [Op("F", f, 0), Op("B", b, 0)]
        f, b = f + 1, b + 1
    return ops + [Op("B", j, 0) for j in range(b, m)]


def interleaved_order(p: int, m: int, d: int, v: int) -> list[Op]:
    total = m * v
    fwd = lambda k: Op("F", (k // (p * v)) * p + k % p, (k // p) % v)
    bwd = lambda k: Op("B", (k // (p * v)) * p + k % p, v - 1 - (k // p) % v)
    warm = min((p - d - 1) * 2 + (v - 1) * p, total)
    ops = [fwd(k) for k in range(warm)]
    f, b = warm, 0
    while f < total:
        ops += [fwd(f), bwd(b)]
        f, b = f + 1, b + 1
    return ops + [bwd(k) for k in range(b, total)]


def simulate(orders: list[list[Op]], v: int) -> list[list[tuple]]:
    p, n_stages = len(orders), len(orders) * v
    done: dict[tuple, float] = {}
    ptr, free = [0] * p, [0.0] * p
    timeline: list[list[tuple]] = [[] for _ in range(p)]
    while any(ptr[d] < len(orders[d]) for d in range(p)):
        for d in range(p):
            if ptr[d] == len(orders[d]):
                continue
            op = orders[d][ptr[d]]
            vs = op.chunk * p + d
            if op.kind == "F":
                dep = ("F", op.mb, vs - 1) if vs > 0 else None
            else:
                dep = ("B", op.mb, vs + 1) if vs < n_stages - 1 else ("F", op.mb, vs)
            if dep is not None and dep not in done:
                continue
            start = max(free[d], done.get(dep, 0.0))
            end = start + (1.0 if op.kind == "F" else 2.0) / v
            done[(op.kind, op.mb, vs)] = end
            timeline[d].append((start, end, op))
            free[d], ptr[d] = end, ptr[d] + 1
    return timeline


def idle_intervals(timeline: list[list[tuple]]) -> list[tuple[int, float, float]]:
    makespan = max(e for dev in timeline for _, e, _ in dev)
    gaps = []
    for d, dev in enumerate(timeline):
        cursor = 0.0
        for s, e, _ in dev:
            if s > cursor + 1e-9:
                gaps.append((d, cursor, s))
            cursor = e
        if makespan > cursor + 1e-9:
            gaps.append((d, cursor, makespan))
    return gaps


def tx(t: float) -> float:
    return X0 + t * SX


class PipelineBubble(Scene):
    def construct(self):
        self.camera.background_color = BG

        row_labels = VGroup(*[Text(f"GPU {d}", font_size=20).move_to([X0 - 0.65, y, 0]) for d, y in enumerate(ROW_Y)])
        lanes = VGroup(*[
            Rectangle(width=T_MAX * SX, height=ROW_H, stroke_color=GREY_D, stroke_width=1)
            .move_to([tx(T_MAX / 2), y, 0]) for y in ROW_Y
        ])
        axis_y = ROW_Y[-1] - ROW_H / 2 - 0.15
        axis = Line([tx(0), axis_y, 0], [tx(T_MAX), axis_y, 0], color=GREY_B, stroke_width=2)
        ticks = VGroup(*[
            VGroup(Line([tx(k), axis_y, 0], [tx(k), axis_y - 0.08, 0], color=GREY_B),
                   Text(str(k), font_size=16, color=GREY_B).next_to([tx(k), axis_y - 0.08, 0], DOWN, buff=0.06))
            for k in range(0, 35, 5)
        ])
        axis_title = Text("time (units of one full-stage forward)", font_size=18, color=GREY_B).next_to(ticks, DOWN, buff=0.1)
        grid = VGroup(row_labels, lanes, axis, ticks, axis_title)

        formula = MathTex(r"\text{bubble} = \frac{p-1}{vm+p-1}", font_size=36).to_edge(UP, buff=0.3)

        def v_label(v: int) -> MathTex:
            return MathTex(rf"v = {v}", font_size=36, color=YELLOW).next_to(formula, RIGHT, buff=0.5)

        def title(v: int) -> Text:
            txt = "1F1B" if v == 1 else "Interleaved 1F1B"
            return Text(txt, font_size=28).to_corner(UL, buff=0.35)

        def build_pass(v: int):
            orders = [one_f_one_b_order(P, M, d) if v == 1 else interleaved_order(P, M, d, v) for d in range(P)]
            timeline = simulate(orders, v)
            makespan = max(e for dev in timeline for _, e, _ in dev)
            gaps = idle_intervals(timeline)
            clock = ValueTracker(0.0)
            mobs = VGroup()

            def grow_block(s: float, e: float, y: float, fill, stroke, stroke_w: float, fill_op: float):
                def make():
                    t = clock.get_value()
                    w = max(1e-3, (min(t, e) - s) * SX)
                    r = Rectangle(width=w, height=ROW_H, fill_color=fill, fill_opacity=fill_op,
                                  stroke_color=stroke, stroke_width=stroke_w)
                    r.move_to([tx(s) + w / 2, y, 0])
                    return r.set_opacity(0) if t <= s else r
                return always_redraw(make)

            for d, (s, e) in [(g[0], (g[1], g[2])) for g in gaps]:
                mobs.add(grow_block(s, e, ROW_Y[d], GREY_D, RED, 2, 0.85))
            for d, dev in enumerate(timeline):
                for s, e, op in dev:
                    mobs.add(grow_block(s, e, ROW_Y[d], COLORS[(op.kind, op.chunk)], BG, 1.5, 1.0))
                    label = Text(str(op.mb), font_size=16 if v == 1 else 12, color=BLACK).move_to([tx((s + e) / 2), ROW_Y[d], 0]).set_opacity(0.0)
                    label.add_updater(lambda m, e=e: m.set_opacity(1.0 if clock.get_value() >= e - 1e-6 else 0.0))
                    mobs.add(label)

            def bubble_text():
                t = clock.get_value()
                idle = sum(max(0.0, min(t, ge) - gs) for _, gs, ge in gaps)
                frac = idle / (P * t) if t > 1e-6 else 0.0
                return Text(f"bubble = idle / total = {frac:.3f}", font_size=22).move_to([0, 2.2, 0]).to_edge(RIGHT, buff=0.45)

            counter = always_redraw(bubble_text)
            cursor = always_redraw(lambda: Line([tx(clock.get_value()), ROW_Y[0] + ROW_H / 2 + 0.1, 0],
                                                [tx(clock.get_value()), axis_y, 0], color=YELLOW, stroke_width=2))
            return clock, makespan, VGroup(mobs, cursor), counter

        clock1, span1, pass1, counter1 = build_pass(1)
        title1, v1 = title(1), v_label(1)
        self.add(grid, formula, v1, title1, pass1, counter1)
        self.wait(0.3)
        self.play(clock1.animate.set_value(span1), run_time=SWEEP, rate_func=linear)
        self.wait(0.6)

        clock2, span2, pass2, counter2 = build_pass(2)
        title2, v2 = title(2), v_label(2)
        self.play(FadeOut(pass1), FadeOut(counter1), FadeTransform(title1, title2), FadeTransform(v1, v2), run_time=0.5)
        self.add(pass2, counter2)
        self.play(clock2.animate.set_value(span2), run_time=SWEEP * span2 / span1, rate_func=linear)
        self.wait(0.6)

        # Back to the opening frame (empty grid, v = 1, bubble 0.000) for a seamless loop.
        clock1.set_value(0.0)
        self.play(FadeOut(pass2), FadeOut(counter2), FadeTransform(title2, title(1)), FadeTransform(v2, v_label(1)),
                  FadeIn(pass1), FadeIn(counter1), run_time=0.5)
        self.wait(0.3)
