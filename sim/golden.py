"""What the board has to find in the five photographs of demos/photos: writes pynq/golden.json for the smoke test and the demos.

    python sim/golden.py

Every number comes from the integer reference in y8head/, not from the driver or the processor engine that the smoke test
checks. Per size of the frame and photograph: a digest of the pixels, a digest of the candidate records (all 64-bit words that
the logic returns at a confidence of 0.25), and the detections after non-maximum suppression: class, score, corners. The last
entry has digests of the records with fewer bits for the weights of one branch, for demos/what_and_where.py.
"""
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectors import BOX_BITS, CLS_BITS, DECODE, ROOT, branches, data, golden_head, np, record_words

from y8head import core
from y8head.fullnet import IntNetwork, load_stats
from y8head.program import parse_records

SIZES = (640, 480, 320)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    net = IntNetwork(*load_stats(ROOT / "results" / "calibration_full.npz"), ROOT / "data" / "yolov8n.pt")
    box, cls = branches(BOX_BITS, CLS_BITS)
    fewer = {f"{b}-bit {name}": branches(replace(BOX_BITS, w=b), CLS_BITS) if name == "box" else branches(BOX_BITS, replace(CLS_BITS, w=b))
             for b in (3, 4) for name in ("class", "box")}
    out = {}
    for size in SIZES:
        out[str(size)] = {}
        for p in sorted((ROOT / "demos" / "photos").glob("*.jpg")):
            frame = data.read_image(p, size)[0]
            maps = net.run(frame)
            words = record_words(golden_head(maps, box, cls, DECODE, 0.25, size)[1])
            b, s, c = parse_records(words, DECODE.frac, cls.frac)
            keep, _ = core.nms(b, s, c, 0.7, 300)
            found = [[int(c[k]), round(float(1 / (1 + np.exp(-s[k]))), 3), *(round(float(v), 1) for v in b[k])] for k in keep]
            out[str(size)][p.name] = dict(frame=digest(frame), candidates=len(words) // 2, records=digest(words), detections=found,
                                          fewer_bits={k: digest(record_words(golden_head(maps, *v, DECODE, 0.25, size)[1])) for k, v in fewer.items()})
            print(f"{size} {p.name:12s} {len(words) // 2:3d} candidates  " + ", ".join(net.names[f[0]] for f in found))
    text = re.sub(r"\[\s+([^\[\]]+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", json.dumps(out, indent=1))      # one detection per line
    (ROOT / "pynq" / "golden.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
