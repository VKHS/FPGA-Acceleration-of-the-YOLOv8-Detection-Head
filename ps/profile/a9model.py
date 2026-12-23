"""Cycles of a Cortex-A9 from a block profile: every executed block is scheduled on a model of the pipeline.

Input: the disassembly of the program and the output of the QEMU plugin (how often each block ran, cache misses).
Model: two instructions decoded per clock; one NEON/VFP instruction issued per clock, in order; one memory access per
clock; integer instructions run ahead of a waiting NEON queue. Issue cycles, operand and result cycles of the NEON and
VFP instructions are those of the Cortex-A9 NEON MPE Technical Reference Manual (ARM DDI 0409, tables 3-2 to 3-9).
A consumer may issue when  t >= t_producer + result - source + 1;  an accumulator fed by a multiply is forwarded.
Every block is scheduled in steady state: several copies back to back, the growth per copy is its cost. QEMU also ends a block
where a page of 4 KB ends. Such pieces are joined first, or the cost of a loop would depend on where the linker has put it.
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

REG = re.compile(r"\b(r\d+|sl|fp|ip|sp|lr|pc|[sdq]\d+)\b")
ALIAS = {"sl": "r10", "fp": "r11", "ip": "r12", "sp": "r13", "lr": "r14", "pc": "r15"}


def _expand(tok):
    """Names of the 32-bit core registers or 64-bit NEON registers behind an operand."""
    tok = ALIAS.get(tok, tok)
    k, n = tok[0], int(tok[1:]) if tok[1:].isdigit() else 0
    if k == "q":
        return [f"d{2 * n}", f"d{2 * n + 1}"]
    if k == "s":
        return [f"d{n // 2}"]
    return [tok]


def _regs(text):
    out = []
    for lo, hi in re.findall(r"([ds]\d+)-([ds]\d+)", text):
        k = lo[0]
        for i in range(int(lo[1:]), int(hi[1:]) + 1):
            out += _expand(f"{k}{i}")
    for t in REG.findall(re.sub(r"[ds]\d+-[ds]\d+", "", text)):
        out += _expand(t)
    return out


def _split(ops):
    out, depth, cur = [], 0, ""
    for ch in ops:
        depth += ch in "{["
        depth -= ch in "}]"
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + [cur.strip()] if cur.strip() else out


@lru_cache(maxsize=None)
def decode(text):
    """(unit, issue cycles, [(register, cycle it is needed)], [(register, cycle it is ready)], accumulator forwarding)"""
    m, _, ops = text.partition("\t")
    ops = ops.split("@")[0].split("<")[0].strip()
    o = _split(ops)
    base = m.split(".")[0]
    typ = m.split(".")[1] if "." in m else ""
    wide = any(x.startswith("q") for x in o[:1])
    src = lambda i, c: [(r, c) for x in o[i:i + 1] for r in _regs(x)]
    dst = lambda c: [(r, c) for r in _regs(o[0])] if o else []
    if base.startswith("v") and base not in ("vmrs", "vmsr"):
        scalar = not any(re.search(r"\b[q]\d", x) for x in o) and (typ in ("f32", "f64") and any(re.search(r"\bs\d", x) for x in o) or typ == "f64")
        if base.startswith(("vld1", "vst1")):
            regs = _regs(o[0])
            n = len(regs) if not re.search(r"\[", o[0]) else 1
            al = ":" in o[1]
            cyc = {1: 2, 2: 2, 3: 3, 4: 3}.get(n, n) - al
            addr = [(r, 1) for r in _regs(o[1])]
            up = [(r, 1) for r in _regs(o[1])[:1]] if "!" in o[1] or len(o) > 2 else []
            if base.startswith("vld1"):
                return "nmem", cyc, addr, [(r, cyc) for r in regs] + up, False
            return "nmem", cyc, addr + [(r, 1) for r in regs], up, False
        if base in ("vldr", "vstr"):
            a = [(r, 1) for r in _regs(o[1])]
            return ("nmem", 1, a, dst(1), False) if base == "vldr" else ("nmem", 1, a + src(0, 1), [], False)
        if base.startswith(("vldmia", "vstmia", "vpush", "vpop", "vldmdb", "vstmdb")):
            r = _regs(o[-1])
            n = max(1, len(set(r)) )
            a = [(x, 1) for x in _regs(o[0])] if len(o) > 1 else [("r13", 1)]
            return ("nmem", n, a, [(x, 1) for x in r], False) if base.startswith(("vldm", "vpop")) else ("nmem", n, a + [(x, 1) for x in r], [], False)
        if base in ("vmull", "vmlal", "vmlsl"):
            c, res = (2, 7) if typ.endswith("32") else (1, 6)
            s = src(1, 2) + src(2, 2)
            return "neon", c, s + (src(0, 3) if base != "vmull" else []), dst(res), True
        if base in ("vmla", "vmls", "vmul") and typ.startswith("f"):
            c = 2 if wide else 1
            r = (9 if base != "vmul" else 5) + wide
            if scalar:
                r = 8 if base != "vmul" else 5
            return "neon", c, src(1, 2) + src(2, 2) + (src(0, 3) if base != "vmul" else []), dst(r), False
        if base in ("vmla", "vmls", "vmul"):
            c = (2 if typ.endswith("32") else 1) * (2 if wide else 1)
            return "neon", c, src(1, 2) + src(2, 2) + (src(0, 3) if base != "vmul" else []), dst(6 + wide), True
        if base == "vpadal":
            return "neon", 1, src(1, 1) + src(0, 3), dst(6), False
        if base in ("vrshl", "vshl", "vqrshl", "vqshl"):
            return "neon", 2 if wide else 1, src(1, 1) + src(2, 1), dst(5 if wide else 4), False
        if base in ("vdiv", "vsqrt"):
            return "neon", 10 if typ == "f32" else 20, src(1, 2) + src(2, 2), dst(15 if typ == "f32" else 25), False
        if base in ("vrecps", "vrsqrts"):
            return "neon", 2 if wide else 1, src(1, 2) + src(2, 2), dst(10), False
        if typ.startswith("f") or ".f" in m:
            return "neon", 2 if wide else 1, src(1, 2) + src(2, 2), dst(4 if scalar else 5 + wide), False
        if base in ("vmov", "vdup") and len(o) >= 2 and re.match(r"r\d|sl|fp|ip|lr|sp", o[0]):
            return "neon", 1, src(1, 1) + src(2, 1), [(r, 12) for x in o[:1] for r in _regs(x)], False  # NEON to core: 11 more
        return "neon", 1, src(1, 2) + src(2, 2) + (src(0, 2) if base in ("vbsl", "vbit", "vbif", "vsra") else []), dst(4 if base.startswith(("vmax", "vmin", "vpmax", "vq", "vc")) else 3), False
    if base.startswith(("ldr", "ldm", "pop", "str", "stm", "push", "pld", "ldrd", "strd")) :
        a = [(r, 0) for x in o[1:] for r in _regs(x)] if base not in ("pop", "push") else [("r13", 0)]
        regs = _regs(o[0]) if base.startswith(("ldr", "str")) else _regs(o[-1])
        n = max(1, (len(regs) + 1) // 2) if base.startswith(("ldm", "stm", "pop", "push")) else 1
        up = [(r, 1) for x in o[1:2] for r in _regs(x)[:1]] if ("!" in ops or (len(o) > 2 and o[1].endswith("]"))) else []
        if base.startswith(("ldr", "ldm", "pop")):
            return "mem", n, a, [(r, 3 + (base[3:4] in ("b", "h", "s"))) for r in regs] + up, False
        return "mem", n, a + [(r, 0) for r in regs], up, False
    if base in ("b", "bl", "bx", "blx") or re.fullmatch(r"b[a-z]{2}|bl[a-z]{2}", base) and not base.startswith(("bic", "bfi", "bfc")):
        return "branch", 1, [("flags", 0)] if base not in ("b", "bl", "bx", "blx") else [(r, 0) for r in _regs(ops)], [], False
    if base.startswith(("mul", "mla", "smull", "umull", "smlal", "umlal", "smla", "smul")):
        n = 2 if "ull" in base or "lal" in base else 1
        k = 2 if n == 2 else 1
        return "mul", n, [(r, 0) for x in o[k:] for r in _regs(x)], [(r, 4) for x in o[:k] for r in _regs(x)], False
    if base.startswith(("cmp", "cmn", "tst", "teq")):
        return "alu", 1, [(r, 0) for r in _regs(ops)], [("flags", 1)], False
    cond = re.search(r"(eq|ne|cs|cc|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)$", base)
    s = [(r, 0) for x in o[1:] for r in _regs(x)] + ([("flags", 0)] + src(0, 0) if cond else [])
    return "alu", 1, s, dst(1) + ([("flags", 1)] if base.endswith("s") else []), False


def schedule(block, copies=10, trace=None):
    """Clocks per execution of a block in steady state. trace: a list that receives (copy, text, unit, issue clock, clocks)."""
    ready, fwd = defaultdict(lambda: -99), {}
    used = defaultdict(lambda: [0, 0, 0])       # clock -> decoded, memory, (unused)
    d_t, n_t, mem_t, ends = 0, 0, 0, []
    for c in range(copies):
        for text in block:
            unit, cyc, src, dst, mac = decode(text)
            while used[d_t][0] >= 2:            # decode: two per clock, in order
                d_t += 1
            used[d_t][0] += 1
            t = max([d_t] + [(fwd[r] if mac and s == 3 and r in fwd else ready[r] - s + 1) for r, s in src])
            if unit in ("neon", "nmem"):
                t = max(t, n_t)
                if unit == "nmem":
                    t = max(t, mem_t)
                    mem_t = t + cyc
                n_t = t + cyc
            elif unit == "mem":
                t = max(t, mem_t)
                mem_t = t + cyc
            if trace is not None:
                trace.append((c, text, unit, t, cyc))
            for r, res in dst:
                ready[r] = t + res
                if unit == "neon" and mac:
                    fwd[r] = t + cyc
                else:
                    fwd.pop(r, None)
            if unit == "branch":
                d_t += 1                        # the fetch redirect ends the decode group
            if unit in ("neon", "nmem") and n_t - d_t > 16:
                d_t = n_t - 16                  # the queue in front of the NEON unit is finite
        ends.append(max(d_t, n_t))
    k = copies // 2
    return (ends[-1] - ends[k - 1]) / (copies - k)


def read_disassembly(path):
    code, name, names = {}, "", {}
    for line in open(path):
        if line.endswith(">:\n"):
            name = line.split("<")[1][:-3]
        elif line.startswith(" ") and ":\t" in line:
            a, t = line.split(":\t", 1)
            a = int(a, 16)
            code[a] = t.strip()
            names[a] = name
    return code, names


def join(blocks, code):
    """Puts blocks together that were cut by the end of a page and not by a branch. blocks: {(address, instructions): executions}"""
    blocks = defaultdict(int, blocks)
    for pc, n in sorted(blocks, reverse=True):                      # from behind: the rest of a block is complete when its turn comes
        end = pc + 4 * n
        rest = max((k for k in blocks if k[0] == end), key=blocks.get, default=None) if end % 4096 == 0 else None
        if rest is None or decode(code.get(end - 4, "nop"))[0] == "branch":
            continue
        both = min(blocks[pc, n], blocks[rest])
        blocks[pc, n] -= both
        blocks[rest] -= both
        blocks[pc, n + rest[1]] += both
    return {k: v for k, v in blocks.items() if v}


def analyse(profile, code, names, cache={}):
    """Totals of one run: clocks of the pipeline model, instructions, NEON instructions, per function, cache line."""
    clocks, insns, neon, per, mem, blocks = 0.0, 0, 0, defaultdict(float), {}, defaultdict(int)
    for line in open(profile):
        f = line.split()
        if f[0] == "M":
            mem = {f[i]: int(f[i + 1]) for i in range(1, len(f), 2)}
        else:
            blocks[int(f[1], 16), int(f[2])] += int(f[3])
    for (pc, n), count in join(blocks, code).items():
        key = (pc, n)
        if key not in cache:
            block = tuple(code.get(pc + 4 * i, "nop") for i in range(n))
            cache[key] = (schedule(block), sum(b.startswith("v") for b in block))
        c, v = cache[key]
        clocks += c * count
        insns += n * count
        neon += v * count
        per[names.get(pc, "?")] += c * count
    return dict(clocks=clocks, instructions=insns, neon=neon, functions=dict(sorted(per.items(), key=lambda t: -t[1])[:12]), cache=mem)
