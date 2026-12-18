import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "sim", ROOT / "pynq"):
    sys.path.insert(0, str(p))
