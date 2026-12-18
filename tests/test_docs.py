"""Every link, anchor and picture of the documents exists, and the generated tables are those of the files in results/."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [p for p in ROOT.rglob("*.md") if not {"build", "data", ".venv"} & set(p.relative_to(ROOT).parts[:1])] + [ROOT / "data" / "README.md"]


def anchors(path):
    """Anchors as GitHub makes them from headings, plus explicit ones."""
    text = path.read_text()
    out = set(re.findall(r'<a name="([^"]+)"', text))
    for h in re.findall(r"^#+ +(.+)$", re.sub(r"```.*?```", "", text, flags=re.S), re.M):
        h = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", h).strip().lower()
        out.add(re.sub(r"[^\w\- ]", "", h).replace(" ", "-"))
    return out


def test_links():
    bad = []
    for p in DOCS:
        text = re.sub(r"```.*?```", "", p.read_text(), flags=re.S)
        links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
        for l in links:
            if re.match(r"https?:|mailto:", l):
                continue
            path, _, frag = l.partition("#")
            target = (p.parent / path).resolve() if path else p
            if not target.exists():
                bad.append(f"{p.relative_to(ROOT)}: {l}")
            elif frag and target.suffix == ".md" and frag not in anchors(target):
                bad.append(f"{p.relative_to(ROOT)}: {l} (no such heading)")
    assert not bad, "\n".join(bad)


def test_every_figure_is_used():
    text = "".join(p.read_text() for p in DOCS)
    unused = [f.name for f in (ROOT / "figures").glob("*/*.png") if f.name not in text]
    assert not unused, unused


def test_tables_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
