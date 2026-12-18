"""The front page figure: one frame from pixels to boxes, with the real maps of every stage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matplotlib.colors import LinearSegmentedColormap
from style import *

EX = load("example")
NPZ = np.load(ROOT / "build" / "example.npz")
ramp = lambda *c: LinearSegmentedColormap.from_list("r", list(c))


def main():
    W, H = 11, 4.5
    c = Canvas(W, H)
    c.text(0.3, H - 0.22, "From pixels to boxes: one frame through processor and logic", size=BASE + 1, ha="left")

    def picture(x, y, w, h, a, edge="#c5c5c5", **kw):
        ax = c.fig.add_axes([x / W, y / H, w / W, h / H])
        ax.imshow(a, interpolation=kw.pop("interpolation", "nearest"), **kw)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(edge)
            s.set_linewidth(0.8)
        return ax

    rgb = NPZ["rgb"][107:533]                      # the letterboxed photograph without its bars
    pw, ph, m, mid = 1.62, 1.62 * 426 / 640, 0.74, 2.12
    ys = [mid + m / 2 + 0.16, mid - m / 2, mid - 1.5 * m - 0.16]
    x = 0.3
    picture(x, mid - ph / 2, pw, ph, rgb, interpolation="bilinear")
    c.text(x + pw / 2, mid + ph / 2 + 0.14, "640 × 640 pixels", color=SOFT)
    x += pw
    c.arrow([(x, mid), (x + 0.2, mid)], color=PS, lw=2)
    x += 0.2
    c.block(x, mid - 0.72, 1.22, 1.44, "Processor", "backbone and neck,\n8-bit integers,\nNEON on two\nCortex-A9 cores", kind="ps", lw=1.6)
    x += 1.22
    fx = x + 0.24
    for y, k in zip(ys, (3, 4, 5)):
        a = NPZ[f"feat{k}"]
        c.arrow([(x, mid), (x + 0.12, mid), (x + 0.12, y + m / 2), (fx, y + m / 2)], color=PS, lw=1.6)
        picture(fx, y, m, m, a, cmap=ramp("#ffffff", "#8f7aea", "#2b1480"), vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5))
        c.text(fx + m / 2, y - 0.09, f"P{k}, {a.shape[0]} × {a.shape[0]}", color=SOFT)
    c.text(fx + m / 2, 3.62, "feature maps", color=INK, bold=True)
    px = fx + m + 0.14
    c.frame(px, 0.42, 3.64, 3.5, "", kind="pl", fill="#f7fcfa")
    c.text(px + 0.1, 0.24, "Programmable logic: one engine of 288 multiply-accumulates per clock", color=SOFT, ha="left")
    cx = px + 0.2
    gx = cx + m + 0.3
    bx = gx + m + 0.3
    for y, k in zip(ys, (3, 4, 5)):
        c.arrow([(fx + m, y + m / 2), (cx, y + m / 2)], color=PL, lw=1.6)
        picture(cx, y, m, m, NPZ[f"best{k}"] / 16, cmap=ramp("#ffffff", "#fbd9c6", CLS, "#8f3206"), vmin=-8, vmax=2)
        c.arrow([(cx + m, y + m / 2), (gx, y + m / 2)], color=CLS, lw=1.6)
        M, D = NPZ[f"M{k}"], NPZ[f"D{k}"]
        picture(gx, y, m, m, np.where(M, 2, np.where(D, 1, 0)), cmap=ramp("#f4f4f4", "#9dc8f7", "#0f4a96"), vmin=0, vmax=2)
        c.arrow([(gx + m, y + m / 2), (gx + m + 0.15, y + m / 2), (gx + m + 0.15, mid), (bx, mid)], color=BOX, lw=1.6)
    c.text(cx + m / 2, 3.62, "class branch", bold=True)
    c.text(gx + m / 2, 3.62, "candidates", bold=True)
    c.text(bx + 0.62, 3.62, "box branch", bold=True)
    c.block(bx, mid - 0.72, 1.24, 1.44, "Boxes only\nwhere marked", "then softmax mean,\ndivision, corners", kind="box", lw=1.6)
    x = bx + 1.24
    nx = px + 3.64 + 0.2
    c.arrow([(x, mid), (nx, mid)], color=BOX, lw=2)
    c.block(nx, mid - 0.4, 0.62, 0.8, "NMS", "", kind="ps", lw=1.6)
    c.text((x + nx) / 2 + 0.12, mid + 0.6, "", color=SOFT)
    ox = nx + 0.62 + 0.2
    c.arrow([(nx + 0.62, mid), (ox, mid)], color=PS, lw=2)
    ow = W - 0.3 - ox
    oh = ow * 426 / 640
    ax = picture(ox, mid - oh / 2, ow, oh, rgb, interpolation="bilinear")
    for d in EX["detections"]:
        b = np.array(d["box"]) - [0, 107, 0, 107]
        ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=PAPER, lw=2.2))
        ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fc="none", ec=BOX, lw=1.3))
    c.text(ox + ow / 2, mid + oh / 2 + 0.14, f"{len(EX['detections'])} detections", color=SOFT)
    c.text(ox + ow / 2, mid - oh / 2 - 0.14, f"from {EX['candidates']} candidates,", color=SOFT)
    c.text(ox + ow / 2, mid - oh / 2 - 0.31, f"{EX['candidates'] * 16} bytes", color=SOFT)
    return c.save("overview")


if __name__ == "__main__":
    sys.exit(not main())
