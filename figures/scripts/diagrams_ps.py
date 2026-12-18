"""Diagrams of the processor-only version: the engine, and the clock-by-clock schedule of its inner loop."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

sys.path.insert(0, str(ROOT / "ps" / "profile"))
from a9model import schedule

CC = ["arm-linux-gnueabihf-g++", "-O3", "-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-marm"]


def loop_of(source, *flags):
    """The instructions of the hottest loop: the body of the last backward branch that holds 8-bit multiplies."""
    with tempfile.TemporaryDirectory() as d:
        o = Path(d) / "k.o"
        subprocess.run([*CC, *flags, "-c", str(source), "-o", str(o)], check=True)
        text = subprocess.run(["arm-linux-gnueabihf-objdump", "-d", "--no-show-raw-insn", str(o)], check=True, capture_output=True, text=True).stdout
    best = None
    code = {}
    for line in text.splitlines():
        m = re.match(r"\s+([0-9a-f]+):\t(.*)", line)
        if m:
            code[int(m[1], 16)] = m[2].strip()
    for a, t in code.items():
        m = re.match(r"b(?:ne|gt|hi)\t([0-9a-f]+)", t)
        if m and int(m[1], 16) < a:
            body = [code[k] for k in sorted(code) if int(m[1], 16) <= k <= a]
            if sum("vmull.s8" in b for b in body) == 8 and (best is None or len(body) < len(best)):
                best = body
    return tuple(best)


def engine():
    p = load("ps_profile")["runs"]["int8_640"]
    c = Canvas(11, 6.7)
    c.text(0.3, 6.48, "The PS-only engine: the whole detector on two Cortex-A9 cores, no data copied between operations", size=BASE + 1, ha="left")
    # a: pipeline
    c.frame(0.25, 4.45, 10.5, 1.75, "a   One frame", kind="ps", fill="#f7f5fe")
    two = load("ps_profile")["two_core_speedup"]
    ms = {k: (v["compute"] * 1e3 / two, v) for k, v in p["seconds"].items()}
    steps = [("Frame", "640 × 640 × 3 bytes\nread as 8-bit inputs", "mem", 1.55), ("Backbone", f"27 convolutions\n{ms['backbone'][0]:.0f} ms", "ps", 1.45), ("Neck", f"18 convolutions\n{ms['neck'][0]:.0f} ms", "ps", 1.45),
             ("Head", f"18 convolutions\n{ms['head'][0]:.0f} ms", "ps", 1.45), ("Logit threshold", "best class per cell,\n8 logits per instruction", "ps", 1.65), ("Decode, NMS", "only the survivors\nunder 1 ms", "ps", 1.45)]
    x = 0.45
    for i, (t, s, k, w) in enumerate(steps):
        c.block(x, 4.65, w, 0.98, t, s, kind=k)
        if i:
            c.arrow([(x - 0.23, 5.14), (x, 5.14)])
        x += w + 0.23
    # b: one convolution
    c.frame(0.25, 0.3, 6.2, 3.95, "b   One 3 × 3 convolution", kind="ps", fill=PAPER)
    c.lines(1.35, 3.7, ["input map, rows split", "between two threads"], color=SOFT)
    n, g = 8, 0.2
    for r in range(n):
        for q in range(n):
            c.rect(0.55 + q * g, 1.72 + r * g, g - 0.02, g - 0.02, {True: "#cfc6f6", False: "#ebe7fb"}[r >= 4] if not (2 <= q <= 4 and 4 <= r <= 6) else PS)
    c.text(1.35, 1.5, "core 0 above, core 1 below", color=SOFT)
    c.arrow([(2.2, 2.6), (2.6, 2.6)])
    c.lines(3.35, 3.7, ["three padded lines,", "each copied once"], color=SOFT)
    for r in range(3):
        for q in range(10):
            edge = q in (0, 9)
            on = 3 <= q <= 5
            c.rect(2.65 + q * 0.14, 2.75 - r * 0.28, 0.125, 0.2, "#efefef" if edge else PS if on else "#cfc6f6")
    c.lines(3.35, 1.92, ["a window is three contiguous", "runs of 3 × C bytes"], color=SOFT)
    c.arrow([(4.1, 2.57), (4.5, 2.57)])
    c.block(4.5, 2.05, 1.75, 1.05, "NEON kernel", "2 pixels × 4 filters\n128 products\nper pass, 32 clocks", kind="ps")
    c.arrow([(5.37, 2.05), (5.37, 1.72), (4.95, 1.72), (4.95, 1.2)])
    c.block(4.0, 0.48, 1.9, 0.72, "Requantise", "acc × mul >> shift, saturate", kind="ps", gap=0.17)
    c.arrow([(4.0, 0.84), (3.55, 0.84)])
    c.block(1.95, 0.48, 1.6, 0.72, "SiLU table", "2,048 bytes", kind="ps")
    c.arrow([(1.95, 0.84), (1.5, 0.84)])
    c.text(0.97, 0.84, "output\nbuffer", color=INK)
    # c: shared buffers
    c.frame(6.65, 0.3, 4.1, 3.95, "c   Concatenation without copying", kind="ps", fill=PAPER)
    c.text(6.85, 3.72, "one pixel of a C2f buffer", ha="left", color=SOFT)
    labs = [("a", 0.95, "#cfc6f6"), ("b", 0.95, "#cfc6f6"), ("bottleneck 1", 0.95, "#ebe7fb"), ("bottleneck 2", 0.95, "#ebe7fb")]
    x = 6.85
    for t, w, f in labs:
        c.block(x, 2.95, w - 0.03, 0.5, t, kind="ps", fill=f, bold=False, size=TICK, radius=0.02)
        x += w
    c.block(6.85, 2.05, 1.87, 0.42, "1 × 1 conv writes a, b", kind="none", bold=False, size=TICK)
    c.arrow([(7.78, 2.47), (7.78, 2.95)])
    c.block(8.83, 2.05, 1.75, 0.42, "3 × 3 convs add theirs", kind="none", bold=False, size=TICK)
    c.arrow([(9.2, 2.47), (9.2, 2.95)])
    c.arrow([(10.2, 2.47), (10.2, 2.95)])
    c.lines(6.85, 1.72, ["Tensors that meet in a concatenation share one", "buffer, one scale and one zero point: concatenating,", "splitting and adding need no rescaling."], ha="left")
    c.lines(6.85, 1.0, [f"activations {p['arena_bytes'] / 2**20 - 2.31:.1f} MB, logits 2.3 MB,", f"weights and tables {p['data_bytes'] / 2**20:.1f} MB"], ha="left", color=SOFT)
    return c.save("ps_engine")


def neon():
    src = ROOT / "ps" / "profile" / "kernel_intrinsics.cpp"
    with tempfile.TemporaryDirectory() as d:
        hand = Path(d) / "hand.cpp"
        hand.write_text('#include "kernels.h"\nvoid use(const int8_t *const *a, const int8_t *const *b, const int8_t *w, int r, int n, int32_t *s, int32_t *t) { y8::kernel_i8(a, b, w, r, n, s, t); }\n')
        loops = [("Intrinsics, scheduled by the compiler", loop_of(src)), ("Hand-scheduled assembly (ps/kernels.h)", loop_of(hand, f"-I{ROOT / 'ps'}"))]
    kind = {"vld1": ("load", "#b9b9b9"), "vmull": ("multiply", BOX), "vmlal": ("multiply-accumulate", "#84b9f3"), "vpadal": ("pairwise accumulate", PS)}
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.3), sharex=True, gridspec_kw=dict(left=0.1, right=0.985, top=0.9, bottom=0.2, hspace=0.62))
    out = {}
    for ax, (name, body) in zip(axes, loops):
        tr = []
        per = schedule(body, copies=12, trace=tr)
        n = len(body)
        t0 = min(t for c_, _, u, t, _ in tr if c_ == 8 and u in ("neon", "nmem"))
        busy = 0
        for c_, text, unit, t, cyc in tr:
            x = t - t0
            if x < 0 or x >= per:
                continue
            if unit in ("neon", "nmem"):
                k = text.split(".")[0]
                ax.add_patch(Rectangle((x + 0.04, 1.0), cyc - 0.08, 0.8, fc=kind[k][1], ec="none"))
                busy += min(cyc, per - x)
            else:
                ax.add_patch(Rectangle((x + 0.04, 0.0), 0.92, 0.8, fc="#d9d9d9", ec="none"))
        filled = np.zeros(int(round(per)))
        for c_, text, unit, t, cyc in tr:
            if unit in ("neon", "nmem"):
                for q in range(cyc):
                    if 0 <= t - t0 + q < len(filled):
                        filled[int(t - t0 + q)] = 1
        for i, f in enumerate(filled):
            if not f:
                ax.add_patch(Rectangle((i + 0.04, 1.0), 0.92, 0.8, fc=TINT["hot"], ec=ALERT, lw=0.6))
        ax.set_xlim(0, 56)
        ax.set_ylim(-0.15, 1.95)
        ax.set_yticks([0.4, 1.4], ["integer", "NEON"])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{name}: {per:.0f} clocks for 128 products, {int((filled == 0).sum())} of them waiting", pad=5)
        out[name] = per
    axes[1].set_xlabel("clock of the steady-state loop (Cortex-A9 pipeline model, timings of ARM DDI 0409)")
    h = [Rectangle((0, 0), 1, 1, fc=c_) for _, c_ in kind.values()] + [Rectangle((0, 0), 1, 1, fc=TINT["hot"], ec=ALERT, lw=0.6), Rectangle((0, 0), 1, 1, fc="#d9d9d9")]
    fig.legend(h, [a for a, _ in kind.values()] + ["waiting for an operand", "integer instruction"], loc="lower center", ncol=6, bbox_to_anchor=(0.54, -0.005), handlelength=1.2, columnspacing=1.6)
    fig.canvas.draw()
    DIAGRAMS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIAGRAMS / "neon_schedule.png", dpi=200)
    plt.close(fig)
    print("neon_schedule.png", out)
    return True


if __name__ == "__main__":
    ok = [engine(), neon()]
    sys.exit(not all(ok))
