"""Ring all-reduce on 8 GPUs: reduce-scatter (7 steps) then all-gather (7 steps).

Each GPU's bar is its tensor M cut into N = 8 chunks. A segment's brightness is the number of
GPUs' contributions it already holds (1/8 .. 8/8). Every step, every GPU sends exactly one chunk
clockwise to its neighbour.
"""

from manim import *
import numpy as np

N = 8
BG = "#0f1117"
CHUNK_COLORS = [BLUE, TEAL, GREEN, YELLOW, GOLD, ORANGE, RED, PURPLE]
RING_CENTER = np.array([0.0, -0.45, 0.0])
RADIUS = 2.25
SEG = 0.24  # segment width
STEP_TIME = 0.32
SETTLE_TIME = 0.12
PACKET_RADIUS = RADIUS - 0.62  # packets travel inside the ring, clear of the labels


def gpu_angle(r: int) -> float:
    """GPU 0 at the top, increasing clockwise."""
    return PI / 2 - r * TAU / N


def gpu_pos(r: int, radius: float = RADIUS) -> np.ndarray:
    a = gpu_angle(r)
    return RING_CENTER + radius * np.array([np.cos(a), np.sin(a), 0.0])


def opacity(count: int) -> float:
    return 0.18 + 0.82 * (count - 1) / (N - 1)


class RingAllreduce(Scene):
    def construct(self):
        self.camera.background_color = BG

        ring = Circle(radius=RADIUS, color=GREY_D, stroke_width=2).move_to(RING_CENTER)
        gpus, bars = VGroup(), []
        for r in range(N):
            node = Circle(radius=0.38, color=WHITE, stroke_width=2, fill_color=BG, fill_opacity=1).move_to(gpu_pos(r))
            label = Text(f"GPU {r}", font_size=15).move_to(node)
            gpus.add(VGroup(node, label))
            bar = VGroup(*[
                Square(side_length=SEG, stroke_width=1, stroke_color=GREY_B,
                       fill_color=CHUNK_COLORS[c], fill_opacity=opacity(1))
                for c in range(N)
            ]).arrange(RIGHT, buff=0.02)
            dx, dy = np.cos(gpu_angle(r)), np.sin(gpu_angle(r))
            anchor = gpu_pos(r) + 0.5 * np.array([dx, dy, 0.0])
            shift = np.array([
                np.sign(dx) * bar.width / 2 if abs(dx) > 0.3 else 0.0,
                np.sign(dy) * (bar.height / 2 + 0.05) if abs(dy) > 0.3 else 0.0,
                0.0,
            ])
            bar.move_to(anchor + shift)
            bars.append(bar)

        title = Text("Reduce-scatter", font_size=34, color=YELLOW).to_edge(UP, buff=0.3)
        formula_rs = MathTex(r"V_{\text{RS}} = V_{\text{AG}} = \frac{N-1}{N}M", font_size=34)
        formula_ar = MathTex(r"V_{\text{AR}} = 2\,\frac{N-1}{N}M", font_size=34)
        for f in (formula_rs, formula_ar):
            f.to_corner(UL, buff=0.45).shift(DOWN * 0.55)
        legend = VGroup(
            Text("bar = one GPU's tensor M, cut into N = 8 chunks", font_size=16, color=GREY_A),
            Text("brightness = contributions summed so far", font_size=16, color=GREY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).to_corner(DL, buff=0.35)

        def counter(k: int) -> VGroup:
            return VGroup(
                Text(f"step {k} / 14", font_size=24),
                MathTex(rf"\text{{sent per GPU}} = {k}\cdot M/8", font_size=28),
            ).arrange(DOWN, aligned_edge=RIGHT, buff=0.15).to_corner(UR, buff=0.45).shift(DOWN * 0.55)

        count_mob = counter(0)
        self.add(ring, gpus, *bars, title, formula_rs, legend, count_mob)
        self.wait(0.4)

        counts = np.ones((N, N), dtype=int)  # counts[rank][chunk]

        def run_step(k_global: int, chunk_of, reduce: bool) -> None:
            nonlocal count_mob
            packets, moves, updates = [], [], []
            for r in range(N):
                c = chunk_of(r)
                dst = (r + 1) % N
                pkt = Square(side_length=0.22, stroke_width=0, fill_color=CHUNK_COLORS[c], fill_opacity=1)
                pkt.move_to(gpu_pos(r, PACKET_RADIUS))
                path = ArcBetweenPoints(gpu_pos(r, PACKET_RADIUS), gpu_pos(dst, PACKET_RADIUS), angle=-TAU / N)
                packets.append(pkt)
                moves.append(MoveAlongPath(pkt, path))
                new = counts[dst][c] + counts[r][c] if reduce else N
                updates.append((dst, c, new))
            self.add(*packets)
            self.play(*moves, run_time=STEP_TIME, rate_func=smooth)
            for dst, c, new in updates:
                counts[dst][c] = new
            new_counter = counter(k_global)
            self.play(
                *[bars[dst][c].animate.set_fill(opacity=opacity(new)) for dst, c, new in updates],
                *[FadeOut(p) for p in packets],
                FadeTransform(count_mob, new_counter),
                run_time=SETTLE_TIME,
            )
            count_mob = new_counter

        for k in range(N - 1):
            run_step(k + 1, lambda r, k=k: (r - k) % N, reduce=True)
        self.wait(0.5)

        title_ag = Text("All-gather", font_size=34, color=YELLOW).to_edge(UP, buff=0.3)
        self.play(FadeTransform(title, title_ag), run_time=0.3)
        for k in range(N - 1):
            run_step(N + k, lambda r, k=k: (r + 1 - k) % N, reduce=False)

        self.play(FadeTransform(formula_rs, formula_ar), run_time=0.4)
        self.wait(1.0)

        # Return to the opening frame for a seamless loop.
        title_rs = Text("Reduce-scatter", font_size=34, color=YELLOW).to_edge(UP, buff=0.3)
        formula_back = formula_rs.copy()
        self.play(
            *[seg.animate.set_fill(opacity=opacity(1)) for bar in bars for seg in bar],
            FadeTransform(title_ag, title_rs),
            FadeTransform(formula_ar, formula_back),
            FadeTransform(count_mob, counter(0)),
            run_time=0.8,
        )
        self.wait(0.4)
