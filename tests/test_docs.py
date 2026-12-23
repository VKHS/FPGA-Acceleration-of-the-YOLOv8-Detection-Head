"""Every link, anchor and picture of the documents exists, the commands name programs and options that exist, the generated
tables are those of the files in results/, and the notebooks can be read and find what they import."""
import ast
import importlib
import json
import os
import re
import shlex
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


def commands():
    """Every command of the documents as (document, words): the lines of the code blocks, and `python ...` in the text."""
    for p in DOCS:
        text = p.read_text()
        blocks = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.S)).replace("\\\n", " ")
        for line in blocks.splitlines() + re.findall(r"`(python3? [^`]+)`", re.sub(r"```.*?```", "", text, flags=re.S)):
            words = shlex.split(line, comments=True)
            while words:
                end = words.index("&&") if "&&" in words else len(words)
                command = [w for i, w in enumerate(words[:end]) if not (re.match(r"\w+=", w) and all("=" in v for v in words[:i]))]     # without NAME=value in front
                if command:
                    yield p.relative_to(ROOT), command
                words = words[end + 1:]


def options(script):
    """What a program understands, from its text. The demos have theirs from demos/common.py, further ones as name=dict(...)."""
    text = script.read_text()
    if script.parent.name == "demos":
        text += (script.parent / "common.py").read_text() + "".join(f'"--{n.replace("_", "-")}"' for n in re.findall(r"(\w+)=dict\(", text))
    return set(re.findall(r'"(--[\w-]+)"', text))


def test_commands(tmp_path):
    seen, bad = 0, []
    for p, words in commands():
        name = words[0]
        if name in ("python", "python3"):
            script = ROOT / (words[2].replace(".", "/") + ".py" if words[1] == "-m" else words[1])
            if words[1:3] == ["-m", "pytest"]:
                continue
            unknown = [w for w in words[2:] if w.startswith("--") and w.split("=")[0] not in options(script)] if script.exists() else ["no such file"]
        elif name.endswith(".sh") and "path/to" not in name:
            unknown = [] if os.access(ROOT / name, os.X_OK) else ["no such program"]
        elif name == "g++":                                       # the engine for the board: here without the options for its processor
            words = [w.replace("-O3", "-O0") for w in words if not w.startswith(("-mcpu", "-mfpu"))]
            words[words.index("-o") + 1] = str(tmp_path / "program")
            r = subprocess.run(words, cwd=ROOT, capture_output=True, text=True)
            unknown = [r.stderr[-300:]] if r.returncode else []
        else:
            continue
        seen += 1
        bad += [f"{p}: {' '.join(words)}: {u}" for u in unknown]
    assert seen > 60 and not bad, "\n".join(bad)


def test_notebooks():
    """Every cell is Python, and what it imports from this repository is there."""
    here = {p.stem for p in (ROOT / "pynq").glob("*.py")} | {"y8head"}
    for book in sorted((ROOT / "pynq" / "notebooks").glob("*.ipynb")):
        for cell in json.loads(book.read_text())["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse(re.sub(r"(?m)^\s*[%!].*$", "pass", "".join(cell["source"])), book.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module.split(".")[0] in here:
                    module = importlib.import_module(node.module)
                    missing = [a.name for a in node.names if not hasattr(module, a.name) and importlib.util.find_spec(f"{node.module}.{a.name}") is None]
                    assert not missing, f"{book.name}: {node.module} has no {', '.join(missing)}"


def test_tables_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tables.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
