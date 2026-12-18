"""Write the exponential table of the box decoder: entry d = round((2^12 - 1) * exp(-d / 16)), d = 0..255."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from y8head.quant import exp_table

t = exp_table(10, 4, 12)
assert t[256:].max() == 0 or t[256:].sum() == 0
rows = [", ".join(f"{v:4d}" for v in t[i:i + 16]) for i in range(0, 256, 16)]
(ROOT / "hls/include/y8hls/exp_table.inc").write_text("// hls/scripts/gen_exp_table.py\n" + ",\n".join(rows) + "\n")
(ROOT / "rtl/exp_table.hex").write_text("\n".join(f"{v:03x}" for v in t[:256]) + "\n")
print("entries above zero:", int((t > 0).sum()))
