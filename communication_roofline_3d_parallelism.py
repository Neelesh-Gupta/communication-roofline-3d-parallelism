# %% Setup: pinned installs, imports, seeds
%pip install -q "numpy==2.3.3" "matplotlib==3.10.8"
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

SEED = 0
rng = np.random.default_rng(SEED)
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


@dataclass(frozen=True)
class Link:
    """One interconnect: per-GPU one-way bandwidth and per-message latency."""

    name: str
    bandwidth: float  # bytes/s, unidirectional, per GPU
    latency: float  # seconds (alpha); illustrative order of magnitude


C_PEAK = 989e12  # H100 SXM5 dense BF16 FLOP/s
NVLINK = Link("NVLink 4 (intra-node)", 450e9, 3e-6)
IB = Link("NDR400 InfiniBand (inter-node)", 50e9, 8e-6)
NICS_PER_NODE = 8  # DGX-style H100 node: one NDR400 NIC per GPU
# A ring that spans nodes: NCCL runs one ring per NIC, so 1 hop in 8
# crosses nodes and the cross-node hops share all 8 NICs. Each GPU sends
# 1/8 of its bytes through its NIC and 7/8 over NVLink.
IB_RING = Link(
    "Ring across nodes (8 NICs)",
    min(
        NICS_PER_NODE * IB.bandwidth,
        NVLINK.bandwidth * NICS_PER_NODE / (NICS_PER_NODE - 1),
    ),
    IB.latency,  # every ring step waits for its slowest (cross-node) hop
)
BYTES_BF16 = 2

for link in (NVLINK, IB, IB_RING):
    print(
        f"{link.name:30s} {link.bandwidth / 1e9:3.0f} GB/s"
        f" | alpha {link.latency * 1e6:.0f} us"
        f" | C/B = {C_PEAK / link.bandwidth:6,.0f} FLOPs/byte"
    )
print(
    f"cliff per GPU: {NVLINK.bandwidth / IB.bandwidth:.0f}x"
    f" | a ring across nodes keeps"
    f" {IB_RING.bandwidth / NVLINK.bandwidth:.0%} of NVLink"
)
print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__}")


# %% Alpha-beta cost model
def transfer_time(n_bytes: np.ndarray, link: Link) -> np.ndarray:
    """Alpha-beta model: a fixed latency toll plus bytes / bandwidth."""
    return link.latency + n_bytes / link.bandwidth


def fmt_bytes(n: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n:g} B"


# one b*s*h activation for b=1, s=4096, h=8192
TP_ACTIVATION = 1 * 4096 * 8192 * BYTES_BF16
sizes = np.logspace(3, 9, 300)  # 1 KB .. 1 GB

print(
    f"{'message':>9} | {'NVLink time':>11} {'eff. GB/s':>9}"
    f" | {'IB time':>9} {'eff. GB/s':>9}"
)
for n in (4e3, 64e3, 1e6, 16e6, TP_ACTIVATION, 1e9):
    row = []
    for link in (NVLINK, IB):
        t = transfer_time(np.array(n), link)
        row.append(f"{t * 1e6:9.1f}us {n / t / 1e9:9.1f}")
    print(f"{fmt_bytes(round(n, -3)):>9} | {row[0]:>11} | {row[1]}")
for link in (NVLINK, IB):
    # n_half: the message size at which half the peak bandwidth is reached
    n_half = fmt_bytes(link.latency * link.bandwidth)
    print(f"n_half({link.name.split()[0]}) = alpha * B = {n_half}")

fig, ax = plt.subplots(figsize=(8, 4.5))
for link, color in ((NVLINK, "tab:green"), (IB, "tab:red")):
    eff = sizes / transfer_time(sizes, link) / 1e9
    ax.loglog(sizes, eff, color=color, label=f"{link.name}")
    ax.axhline(link.bandwidth / 1e9, color=color, ls="--", lw=0.8)
    ax.axvline(link.latency * link.bandwidth, color=color, ls=":", lw=0.8)
ax.axvline(
    TP_ACTIVATION,
    color="black",
    lw=1.2,
    label="TP activation (b=1, s=4096, h=8192)",
)
ax.set_xlabel("message size (bytes)")
ax.set_ylabel("effective bandwidth (GB/s)")
ax.set_title("Alpha-beta model: latency-bound left, bandwidth-bound right")
ax.legend(loc="lower right", fontsize=8)
plt.show()


# %% Ring collective simulator
def ring_reduce_scatter(chunks: list[list[np.ndarray]]) -> np.ndarray:
    """In-place ring reduce-scatter; chunks[r][c] is rank r's chunk c.

    Returns the bytes each rank sent.
    """
    n = len(chunks)
    sent = np.zeros(n)
    for k in range(n - 1):
        # every rank sends one chunk to its right neighbour at the same time
        msgs = [
            (r, (r + 1) % n, (r - k) % n, chunks[r][(r - k) % n].copy())
            for r in range(n)
        ]
        for src, dst, c, payload in msgs:
            chunks[dst][c] = chunks[dst][c] + payload
            sent[src] += payload.nbytes
    return sent  # rank r now owns the fully reduced chunk (r + 1) % n


def ring_all_gather(chunks: list[list[np.ndarray]]) -> np.ndarray:
    """In-place ring all-gather; rank r starts owning chunk (r + 1) % n."""
    n = len(chunks)
    sent = np.zeros(n)
    for k in range(n - 1):
        msgs = []
        for r in range(n):
            c = (r + 1 - k) % n
            msgs.append((r, (r + 1) % n, c, chunks[r][c].copy()))
        for src, dst, c, payload in msgs:
            chunks[dst][c] = payload
            sent[src] += payload.nbytes
    return sent


ELEMS = 4096  # float32 per rank -> M = 16 KB, divisible by every N below
print(
    " N | RS sent/M  (N-1)/N | AG sent/M"
    " | AR sent/M  2(N-1)/N | all-reduce correct"
)
for n in (2, 4, 8, 16):
    data = [rng.integers(-5, 5, ELEMS).astype(np.float32) for _ in range(n)]
    total = sum(data)
    m_bytes = data[0].nbytes
    chunks = [list(np.split(x.copy(), n)) for x in data]
    rs = ring_reduce_scatter(chunks)
    owned_ok = all(
        np.allclose(chunks[r][(r + 1) % n], np.split(total, n)[(r + 1) % n])
        for r in range(n)
    )
    ag = ring_all_gather(chunks)
    ar_ok = owned_ok and all(
        np.allclose(np.concatenate(chunks[r]), total) for r in range(n)
    )
    print(
        f"{n:2d} | {rs.max() / m_bytes:9.4f}  {(n - 1) / n:7.4f}"
        f" | {ag.max() / m_bytes:9.4f}"
        f" | {(rs + ag).max() / m_bytes:9.4f}  {2 * (n - 1) / n:8.4f}"
        f" | {ar_ok}"
    )

# %% Per-dimension ratio table
H, L_LAYERS = 8192, 80  # a 70B-class transformer: hidden size, layers


def tp_ratio(h: int, t: int) -> float:
    """Megatron TP per token per layer: 72h^2/t FLOPs (fwd+bwd) vs
    4 ring all-reduces of h BF16 values."""
    flops = 72 * h**2 / t
    comm = 4 * 2 * (t - 1) / t * BYTES_BF16 * h
    return flops / comm  # = 4.5 h / (t - 1): batch and sequence cancel


def pp_ratio(h: int, layers: int, p: int) -> float:
    """PP per token: L/p layers of compute vs one activation sent
    forward and one gradient sent back."""
    return 72 * (layers / p) * h**2 / (2 * BYTES_BF16 * h)  # 18 (L/p) h


def ddp_ratio(tokens: float, d: int) -> float:
    """DDP: 6 * tokens * Psi FLOPs vs a ring all-reduce of Psi BF16
    gradients (Psi cancels)."""
    return 6 * tokens / (2 * (d - 1) / d * BYTES_BF16)


def fsdp_ratio(tokens: float, d: int) -> float:
    """FSDP / ZeRO-3: 2 all-gathers + 1 reduce-scatter = 1.5x DDP."""
    return 6 * tokens / (3 * (d - 1) / d * BYTES_BF16)


rows = [
    ("TP t=8 (in node)", tp_ratio(H, 8), NVLINK),
    ("TP t=16 (2 nodes)", tp_ratio(H, 16), IB_RING),
    ("PP p=8, L=80", pp_ratio(H, L_LAYERS, 8), IB),
    ("DDP d=16, 8k tok", ddp_ratio(8192, 16), IB),
    ("DDP d=16, 32k tok", ddp_ratio(32768, 16), IB),
    ("FSDP d=16, 8k tok", fsdp_ratio(8192, 16), IB),
    ("FSDP d=16, 32k tok", fsdp_ratio(32768, 16), IB),
]
print(
    f"{'dimension':18s} {'FLOPs/B':>9} {'link':>6} {'ceiling':>7}"
    f" {'ratio/ceil':>10}  verdict"
)
for label, ratio, link in rows:
    ceiling = C_PEAK / link.bandwidth
    if ratio >= ceiling:
        verdict = "compute-bound"
    else:
        verdict = f"comm, {ceiling / ratio:.1f}x short"
    print(
        f"{label:18s} {ratio:9,.0f} {link.name.split()[0]:>6}"
        f" {ceiling:7,.0f} {ratio / ceiling:10.2f}  {verdict}"
    )

print()
for t, link in ((8, NVLINK), (16, IB_RING)):
    # TP cannot overlap, so comm time adds to compute time
    exposed = C_PEAK / link.bandwidth / tp_ratio(H, t)
    print(
        f"TP t={t:<2d}: comm = {exposed:.2f}x compute, no overlap"
        f" -> at most {100 / (1 + exposed):.0f}% of peak"
    )
ceiling_ib = C_PEAK / IB.bandwidth
print(
    f"tokens/GPU to clear IB at d=16:"
    f" DDP {ceiling_ib / ddp_ratio(1, 16):,.0f}"
    f" | FSDP {ceiling_ib / fsdp_ratio(1, 16):,.0f}"
)

# %% Two-ceiling roofline plot
intensity = np.logspace(2, 7, 400)
PURPLE, BLUE, ORANGE = "tab:purple", "tab:blue", "tab:orange"
points = (  # (label, ratio, link, color, overlaps compute?)
    [(f"TP t={t}", tp_ratio(H, t), NVLINK, PURPLE, False) for t in (4, 8)]
    + [
        (f"TP t={t}", tp_ratio(H, t), IB_RING, PURPLE, False)
        for t in (16, 32)
    ]
    + [
        (f"FSDP {k}k tok", fsdp_ratio(k * 1024, 16), IB, BLUE, True)
        for k in (4, 8, 32, 128)
    ]
    + [("PP p=8", pp_ratio(H, L_LAYERS, 8), IB, ORANGE, True)]
)


def attainable(ratio: float, link: Link, overlap: bool) -> float:
    """min(C, ratio*B) if comm hides behind compute (the roofline);
    C*rB/(rB + C) if comm and compute add up, as in TP."""
    comm_rate = ratio * link.bandwidth
    if overlap:
        return min(C_PEAK, comm_rate)
    return C_PEAK * comm_rate / (comm_rate + C_PEAK)


fig, ax = plt.subplots(figsize=(9, 5))
for link, color in ((NVLINK, "tab:green"), (IB, "tab:red")):
    roof = np.minimum(C_PEAK, intensity * link.bandwidth) / 1e12
    ax.loglog(intensity, roof, color=color, label=link.name)
    ax.axvline(C_PEAK / link.bandwidth, color=color, ls=":", lw=0.8)
no_overlap = [attainable(x, NVLINK, False) / 1e12 for x in intensity]
ax.loglog(
    intensity, no_overlap, color=PURPLE, ls="--", lw=1,
    label="NVLink, no overlap (TP)",
)
print(f"{'point':14s} | {'FLOPs/byte':>10} | link   | overlap | % of peak")
for label, ratio, link, color, overlap in points:
    flops = attainable(ratio, link, overlap)
    ax.scatter(ratio, flops / 1e12, color=color, zorder=3)
    ax.annotate(
        label, (ratio, flops / 1e12), textcoords="offset points",
        xytext=(4, -10), fontsize=7,
    )
    print(
        f"{label:14s} | {ratio:10,.0f} | {link.name.split()[0]:6s}"
        f" | {'yes' if overlap else 'no':7s} | {100 * flops / C_PEAK:8.1f}%"
    )
ax.set_xlabel("compute-to-communication ratio (FLOPs per byte sent)")
ax.set_ylabel("attainable TFLOP/s per GPU")
ax.set_title("Communication roofline: NVLink and InfiniBand ceilings (H100)")
ax.legend(loc="lower right", fontsize=8)
plt.show()


# %% Pipeline schedule orders
@dataclass(frozen=True)
class Op:
    kind: str  # "F" (forward) or "B" (backward)
    mb: int  # micro-batch index
    chunk: int  # model chunk on this device, 0..v-1


def gpipe_order(p: int, m: int, d: int) -> list[Op]:
    """All forwards, then all backwards."""
    fwd = [Op("F", j, 0) for j in range(m)]
    return fwd + [Op("B", j, 0) for j in range(m)]


def one_f_one_b_order(p: int, m: int, d: int) -> list[Op]:
    """Warm up with p-d-1 forwards, alternate F/B, then drain."""
    warm = min(p - d - 1, m)
    ops = [Op("F", j, 0) for j in range(warm)]
    f, b = warm, 0
    while f < m:
        ops += [Op("F", f, 0), Op("B", b, 0)]
        f, b = f + 1, b + 1
    return ops + [Op("B", j, 0) for j in range(b, m)]


def interleaved_order(p: int, m: int, d: int, v: int) -> list[Op]:
    """Megatron-LM interleaved 1F1B: v model chunks per device,
    micro-batches in groups of p."""
    total = m * v

    def fwd(k: int) -> Op:
        return Op("F", (k // (p * v)) * p + k % p, (k // p) % v)

    def bwd(k: int) -> Op:
        return Op("B", (k // (p * v)) * p + k % p, v - 1 - (k // p) % v)

    warm = min((p - d - 1) * 2 + (v - 1) * p, total)
    ops = [fwd(k) for k in range(warm)]
    f, b = warm, 0
    while f < total:
        ops += [fwd(f), bwd(b)]
        f, b = f + 1, b + 1
    return ops + [bwd(k) for k in range(b, total)]


def show_order(ops: list[Op], v: int, limit: int = 16) -> str:
    tags = [f"{o.kind}{o.mb}" + (f".{o.chunk}" if v > 1 else "") for o in ops]
    return " ".join(tags[:limit]) + (" ..." if len(tags) > limit else "")


P, M, V = 4, 8, 2
print(f"p={P} stages, m={M} micro-batches")
print("F3 = forward of micro-batch 3, B3 = its backward, F3.1 = on chunk 1")
for d in (0, P - 1):
    print(f"GPU {d} GPipe : {show_order(gpipe_order(P, M, d), 1)}")
    print(f"GPU {d} 1F1B  : {show_order(one_f_one_b_order(P, M, d), 1)}")
    inter = show_order(interleaved_order(P, M, d, V), V, limit=12)
    print(f"GPU {d} inter.: {inter}")


# %% Pipeline simulator
def simulate(
    orders: list[list[Op]], v: int, t_fwd: float = 1.0, t_bwd: float = 2.0
) -> list[list[tuple]]:
    """Run each device's fixed op order as early as dependencies allow.

    Virtual stage = chunk * p + device.
    """
    p, n_stages = len(orders), len(orders) * v
    done: dict[tuple, float] = {}
    ptr, free = [0] * p, [0.0] * p
    timeline: list[list[tuple]] = [[] for _ in range(p)]
    while any(ptr[d] < len(orders[d]) for d in range(p)):
        progressed = False
        for d in range(p):
            if ptr[d] == len(orders[d]):
                continue
            op = orders[d][ptr[d]]
            vs = op.chunk * p + d
            if op.kind == "F":
                dep = ("F", op.mb, vs - 1) if vs > 0 else None
            elif vs < n_stages - 1:  # backward waits for the next stage
                dep = ("B", op.mb, vs + 1)
            else:  # ...or, on the last stage, for its own forward
                dep = ("F", op.mb, vs)
            if dep is not None and dep not in done:
                continue
            start = max(free[d], done.get(dep, 0.0))
            end = start + (t_fwd if op.kind == "F" else t_bwd) / v
            done[(op.kind, op.mb, vs)] = end
            timeline[d].append((start, end, op))
            free[d], ptr[d], progressed = end, ptr[d] + 1, True
        if not progressed:
            raise RuntimeError("schedule deadlocked")
    return timeline


def schedule_stats(
    timeline: list[list[tuple]], v: int
) -> tuple[float, float, float]:
    """Makespan, bubble fraction (idle share of device-time) and peak
    in-flight activations, in micro-batches."""
    makespan = max(end for dev in timeline for _, end, _ in dev)
    busy = sum(end - start for dev in timeline for start, end, _ in dev)
    peak = 0.0
    for dev in timeline:
        live = 0.0
        for _, _, op in dev:
            live += (1.0 if op.kind == "F" else -1.0) / v
            peak = max(peak, live)
    return makespan, 1 - busy / (len(timeline) * makespan), peak


schedules = {
    "GPipe": (simulate([gpipe_order(P, M, d) for d in range(P)], 1), 1),
    "1F1B": (simulate([one_f_one_b_order(P, M, d) for d in range(P)], 1), 1),
    f"Interleaved (v={V})": (
        simulate([interleaved_order(P, M, d, V) for d in range(P)], V),
        V,
    ),
}
print(f"p={P} stages, m={M} micro-batches, backward = 2x forward")
print(
    f"{'schedule':17s} | makespan | bubble sim | formula"
    " | peak activations"
)
for name, (tl, v) in schedules.items():
    makespan, bubble, peak = schedule_stats(tl, v)
    formula = (P - 1) / (v * M + P - 1)
    print(
        f"{name:17s} | {makespan:8.1f} | {bubble:10.3f} | {formula:7.3f}"
        f" | {peak:5.1f} micro-batches"
    )

# %% Pipeline Gantt charts
colors = {
    ("F", 0): "#4C72B0",
    ("F", 1): "#9DB9E0",
    ("B", 0): "#DD8452",
    ("B", 1): "#F2BE95",
}
fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
for ax, (name, (tl, v)) in zip(axes, schedules.items()):
    for d, dev in enumerate(tl):
        for start, end, op in dev:
            ax.broken_barh(
                [(start, end - start)], (d - 0.4, 0.8),
                color=colors[(op.kind, op.chunk)], edgecolor="white",
            )
            ax.text(
                (start + end) / 2, d, str(op.mb),
                ha="center", va="center", fontsize=6,
            )
    ax.set_yticks(range(P), [f"GPU {d}" for d in range(P)])
    ax.invert_yaxis()
    ax.set_title(
        f"{name}: blue = forward, orange = backward, white gaps = bubble",
        fontsize=9,
    )
    ax.grid(False)
axes[-1].set_xlabel("time (units of one full-stage forward)")
plt.tight_layout()
plt.show()


# %% Bubble vs micro-batch sweep
def bubble_of(order_fn, m: int, v: int = 1) -> float:
    """Simulated bubble fraction for one schedule at m micro-batches."""
    if v == 1:
        orders = [order_fn(P, m, d) for d in range(P)]
    else:
        orders = [order_fn(P, m, d, v) for d in range(P)]
    return schedule_stats(simulate(orders, v), v)[1]


ms = np.array([4, 8, 16, 32, 64])
sim = {
    "GPipe": [bubble_of(gpipe_order, m) for m in ms],
    "1F1B": [bubble_of(one_f_one_b_order, m) for m in ms],
    "interleaved": [bubble_of(interleaved_order, m, V) for m in ms],
}
formula_1 = (P - 1) / (ms + P - 1)
formula_v = (P - 1) / (V * ms + P - 1)

print(
    " m | GPipe sim | 1F1B sim | (p-1)/(m+p-1)"
    " | interleaved sim | (p-1)/(vm+p-1)"
)
for i, m in enumerate(ms):
    print(
        f"{m:2d} | {sim['GPipe'][i]:9.3f} | {sim['1F1B'][i]:8.3f}"
        f" | {formula_1[i]:13.3f} | {sim['interleaved'][i]:15.3f}"
        f" | {formula_v[i]:14.3f}"
    )

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(ms, formula_1, color="tab:blue", label="(p-1)/(m+p-1)  GPipe = 1F1B")
ax.plot(
    ms, formula_v, color="tab:orange",
    label=f"(p-1)/(vm+p-1)  interleaved, v={V}",
)
ax.scatter(
    ms, sim["GPipe"], marker="o", s=60, facecolors="none",
    edgecolors="tab:blue", label="GPipe (sim)",
)
ax.scatter(ms, sim["1F1B"], marker="x", color="tab:blue", label="1F1B (sim)")
ax.scatter(
    ms, sim["interleaved"], marker="s", color="tab:orange",
    label="interleaved (sim)",
)
ax.set_xscale("log", base=2)
ax.set_xlabel("micro-batches per step (m)")
ax.set_ylabel("bubble fraction")
ax.set_title(f"Pipeline bubble vs micro-batches (p={P})")
ax.legend(fontsize=8)
plt.show()

# %% 8 -> 16 GPU step-time predictor
SEQ = 4096
GLOBAL_TOKENS = 64 * SEQ  # one optimizer step: 64 sequences of 4,096 tokens
PSI = 12 * L_LAYERS * H**2  # params implied by 24bsh^2 fwd FLOPs (~64B)
GPUS_PER_NODE = 8


def step_time(
    t: int, p: int, d: int, ring: Link = IB_RING
) -> dict[str, float]:
    """Seconds per optimizer step for TP=t, PP=p, DP=d (alpha-beta
    model, 100% GEMM efficiency). `ring` is TP's link across nodes."""
    tokens = GLOBAL_TOKENS / d  # tokens each model replica processes
    layers = L_LAYERS / p
    compute = 72 * layers * H**2 * tokens / t / C_PEAK
    tp_link = NVLINK if t <= GPUS_PER_NODE else ring
    m = tokens / SEQ  # micro-batches of one sequence
    # 4 all-reduces per layer per micro-batch, never overlapped
    tp_bytes = 16 * H * (t - 1) / t * layers * tokens
    tp_bw = tp_bytes / tp_link.bandwidth
    tp_lat = 4 * layers * m * 2 * (t - 1) * tp_link.latency  # 2(t-1) steps
    tp_comm = tp_bw + tp_lat
    bubble = (compute + tp_comm) * (p - 1) / m
    p2p = tokens * H * BYTES_BF16 / IB.bandwidth if p > 1 else 0.0
    dp_comm = 2 * (d - 1) / d * BYTES_BF16 * PSI / (t * p) / IB.bandwidth
    # the gradient all-reduce hides behind the backward pass (2/3 of compute)
    dp_exposed = max(0.0, dp_comm - 2 / 3 * compute)
    parts = {
        "compute": compute,
        "TP comm": tp_comm,
        "PP bubble": bubble,
        "PP p2p": p2p,
        "DP exposed": dp_exposed,
    }
    parts["step"] = sum(parts.values())
    parts["tp_latency"] = tp_lat
    ideal = 72 * L_LAYERS * H**2 * GLOBAL_TOKENS / C_PEAK
    parts["mfu"] = ideal / (t * p * d * parts["step"])
    return parts


configs = [
    ("TP=8, 1 node", 8, 1, 1),
    ("TP=16, 2 nodes", 16, 1, 1),
    ("TP=8 x DP=2", 8, 1, 2),
    ("TP=8 x PP=2", 8, 2, 1),
]
results = {name: step_time(t, p, d) for name, t, p, d in configs}
base = results[configs[0][0]]["step"]
print(
    f"h={H}, L={L_LAYERS}, Psi={PSI / 1e9:.1f}B,"
    f" {GLOBAL_TOKENS:,} tokens per step; times in seconds"
)
print(
    f"{'config':14s} | compute | TP comm |   PP |   DP |  step"
    " | speedup | MFU"
)
for name, r in results.items():
    pp = r["PP bubble"] + r["PP p2p"]
    print(
        f"{name:14s} | {r['compute']:7.2f} | {r['TP comm']:7.2f}"
        f" | {pp:4.2f} | {r['DP exposed']:4.2f} | {r['step']:5.2f}"
        f" | {base / r['step']:6.2f}x | {100 * r['mfu']:2.0f}%"
    )
tp16 = results[configs[1][0]]
tp16_bw = tp16["TP comm"] - tp16["tp_latency"]
print(
    f"TP=16 comm = {tp16_bw:.2f} s moving bytes"
    f" + {tp16['tp_latency']:.2f} s ring-step latency"
)
# same TP=16 if all of a node's cross-node traffic shares one 400 Gb/s NIC
one_nic = step_time(16, 1, 1, ring=IB)["step"]
print(f"TP=16 with 1 NIC per node: {one_nic:.2f} s ({base / one_nic:.2f}x)")

fig, ax = plt.subplots(figsize=(9, 3.8))
left = np.zeros(len(results))
part_colors = {
    "compute": "tab:blue",
    "TP comm": "tab:red",
    "PP bubble": "tab:orange",
    "PP p2p": "tab:brown",
    "DP exposed": "tab:gray",
}
for part, color in part_colors.items():
    vals = np.array([r[part] for r in results.values()])
    ax.barh(list(results), vals, left=left, color=color, label=part)
    left += vals
ax.invert_yaxis()
ax.set_xlabel("seconds per optimizer step (lower is better)")
ax.set_title("Same model, same batch: where 16 GPUs spend a step")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()
