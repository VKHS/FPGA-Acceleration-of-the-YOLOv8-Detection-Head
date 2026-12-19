"""YOLOv8n on the PYNQ-Z2 from the command line: photographs, or a dataset, from simple to medium.

    python3 pynq/setup_board.py                            # once
    python3 pynq/run.py photo.jpg                          # prints the objects, writes photo_boxes.jpg
    python3 pynq/run.py --dataset coco8                    # eight images: first check
    python3 pynq/run.py --dataset coco128                  # 128 images
    python3 pynq/run.py --dataset voc07test --images 500   # medium datasets, or a part of them
    python3 pynq/run.py --dataset coco2017val --images 500

Run it in a terminal of the board's Jupyter page, which is root and has PYNQ's Python environment (over ssh: docs/12-board.md, Section 12.2).
Without a board, --simulate runs the same code with the logic in Verilator.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def draw(rgb, boxes, scores, classes, names):
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for b, s, c in zip(boxes, scores, classes):
        color = ("#e6550d", "#3182bd", "#31a354", "#756bb1", "#d6246e", "#8c6d31")[c % 6]
        text = f"{names[c]} {s:.2f}"
        d.rectangle([float(v) for v in b], outline=color, width=3)
        x, y = float(b[0]), max(0.0, float(b[1]) - 13)
        d.rectangle(d.textbbox((x + 2, y), text), fill=color)
        d.text((x + 2, y), text, fill="white")
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--dataset", choices=["coco8", "coco128", "voc07test", "coco2017val"])
    ap.add_argument("--images", type=int, help="only the first N images")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--processor", action="store_true", help="time the version without the logic as well")
    ap.add_argument("--mhz", type=float, help="clock of the logic (default: 100, from the .hwh)")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        os.environ["Y8_SIMULATE"] = "1"
    from measure import measure, read_rgb, save, show
    from y8pynq import Detector, letterbox, open_board, unletterbox

    board = open_board(**({"mhz": a.mhz} if a.mhz and not a.simulate else {}))
    det = Detector(board)
    print(f"{'simulated overlay' if board.simulated else 'PYNQ-Z2'}, logic at {board.mhz:g} MHz")
    for path in map(Path, a.photos):
        rgb = read_rgb(path)
        frame, scale, left, top = letterbox(rgb)
        det.head.set_confidence(a.conf)
        boxes, scores, classes = det(frame)
        boxes = unletterbox(boxes, scale, left, top, *rgb.shape[:2])
        print(path.name, "  ".join(f"{k}: {v:.1f} ms" for k, v in det.ms.items()) if not board.simulated else f"head, PL: {det.head.ms:.1f} ms ({det.head.clocks:,} clocks)")
        for b, s, c in zip(boxes, scores, classes):
            print(f"  {det.classes[c]:14s} {s:.2f}  " + " ".join(f"{v:7.1f}" for v in b))
        out = path.with_name(f"{path.stem}_boxes.jpg")
        draw(rgb, boxes, scores, classes, det.classes).save(out, quality=92)
        print(f"  -> {out}")
    if a.dataset:
        row = measure(det, a.dataset, a.images, a.conf, processor=a.processor)
        show([row], board.simulated)
        if a.processor:
            print(f"{row['identical']} of {row['images']} images: the same boxes with and without the logic")
        print(f"-> {save([row], f'board_{a.dataset}.json')}")


if __name__ == "__main__":
    main()
