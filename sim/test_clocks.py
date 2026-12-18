"""The clock model of y8head/perf.py against the clocks counted in the RTL simulation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectors import ROOT, FloatReference, branches, data, golden_head, np
from vectors import DECODE

from y8head.perf import head_clocks

rows = json.loads((ROOT / "results" / "rtl_sim.json").read_text())
ref, (box, cls) = FloatReference(ROOT / "data" / "yolov8n.pt"), branches()
images = {p.name: p for p in data.load("coco8", ROOT / "data").images}
bad = 0
for r in rows:
    if r["memory"] != "ideal":
        continue
    masks = None
    if r["mode"] == "gated":
        f = ref.features(data.to_input(data.read_image(images[r["image"]])[0]))
        maps, _ = golden_head([box.quantise_input(a, s) for s, a in enumerate(f)], box, cls, DECODE, 0.25)
        masks = [(maps[f"P{k}.M"], maps[f"P{k}.D"]) for k in (3, 4, 5)]
    model = head_clocks(masks, per_layer=True)
    diff = {t["name"]: (t["clocks"], model.get(t["name"])) for t in r["layers"] if t["clocks"] != model.get(t["name"])}
    bad += bool(diff)
    print(f"{r['image']} {r['mode']:6s} RTL {r['clocks']:9d}  model {sum(model.values()):9d}  {'equal' if not diff else diff}")
sys.exit(bad != 0)
