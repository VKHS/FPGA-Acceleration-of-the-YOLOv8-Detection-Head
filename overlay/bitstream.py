"""From the routed design (FASM text of nextpnr) to a bitstream of the XC7Z020, and back.

    python overlay/bitstream.py write top.fasm y8head.bit --database prjxray-db
    python overlay/bitstream.py check top.fasm y8head.bit --database prjxray-db      # read the bits back, compare the features
    python overlay/bitstream.py same  vendor.bit --database prjxray-db               # take a Vivado file apart, build it again

The meaning of every configuration bit comes from the public Project X-Ray database; the file format is the one of AMD's
configuration guide UG470. Three facts about the format that the functions below implement:

  * the memory is an array of 9,996 frames of 101 words. A frame has an address: block type, half, row, column, minor;
  * word 50 of every frame carries a 13-bit code over the frame (single errors can be corrected, double errors detected);
  * the file is a list of register writes. The frames are one long write, with two empty frames after each row, and the
    chip compares a checksum over all writes with the one in the file before it starts the design.
"""
import argparse
import json
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

WORDS, PART = 101, "xc7z020clg400-1"
REG = dict(CRC=0, FAR=1, FDRI=2, CMD=4, CTL0=5, MASK=6, COR0=9, IDCODE=12, COR1=14, WBSTAR=16, TIMER=17, CTL1=24)
CMD = dict(NULL=0, WCFG=1, LFRM=3, RCRC=7, SWITCH=9, GRESTORE=10, START=5, DGHIGH=3, DESYNC=13)


# ---------------------------------------------------------------------------------------------------- frames
def frame_addresses(part):
    """Addresses in the order in which the chip counts them, and after which frames a row of the device ends."""
    addr, last = [], []
    for block, bus in ((0, "CLB_IO_CLK"), (1, "BLOCK_RAM")):
        for half, name in ((0, "top"), (1, "bottom")):
            rows = part["global_clock_regions"][name]["rows"]
            for r in sorted(rows, key=int):
                cols = rows[r]["configuration_buses"][bus]["configuration_columns"]
                for c in sorted(cols, key=int):
                    base = block << 23 | half << 22 | int(r) << 17 | int(c) << 7
                    addr += range(base, base + cols[c]["frame_count"])
                last.append(len(addr) - 1)
    return addr, last


def _ecc_table():
    """Syndrome of every bit of a frame: its number in a count that skips the powers of two."""
    t = np.zeros((WORDS, 32), np.uint32)
    for w in range(WORDS):
        t[w] = w * 32 + np.arange(32) + (0x1360 if w > 0x25 else 0x1340 if w > 6 else 0x1320)
    t[50, :13] = 0
    return t


def ecc(frames):
    """13-bit code of every frame, [n, 101] words -> [n]."""
    table, out = _ecc_table(), np.zeros(len(frames), np.uint32)
    for w in range(WORDS):
        for b in range(32):
            out ^= np.where(frames[:, w] >> np.uint32(b) & 1, table[w, b], 0).astype(np.uint32)
    p = out & 0xFFF
    for s in (8, 4, 2, 1):
        p ^= p >> np.uint32(s)
    return (out ^ (p & 1) << np.uint32(12)) & 0x1FFF


# ---------------------------------------------------------------------------------------------------- file
def _crc_tables():
    t = []
    for v in range(256):
        for _ in range(8):
            v = v >> 1 ^ (0x82F63B78 if v & 1 else 0)
        t.append(v)
    return t


_CRC = _crc_tables()


def crc(reg, words, c=0):
    """Checksum of the chip: CRC-32C over 37 bits per word, the 32 data bits and the 5 bits of the register address."""
    t = _CRC
    tail = []
    for low in range(32):                                  # five more bits: the register address
        v = low
        for _ in range(5):
            v = v >> 1 ^ (0x82F63B78 if v & 1 else 0)
        tail.append(v)
    for w in words:
        c ^= w
        c = t[c & 255] ^ c >> 8
        c = t[c & 255] ^ c >> 8
        c = t[c & 255] ^ c >> 8
        c = t[c & 255] ^ c >> 8
        c = tail[(c ^ reg) & 31] ^ c >> 5
    return c


def packets(words):
    """Split the words behind the synchronisation word into register writes: (register, first word, count)."""
    at, reg = int(np.flatnonzero(words == 0xAA995566)[0]) + 1, None
    while at < len(words):
        h = int(words[at])
        at += 1
        kind, op = h >> 29, h >> 27 & 3
        if kind == 1:
            reg, n = h >> 13 & 0x3FFF, h & 0x7FF
        elif kind == 2:
            n = h & 0x7FFFFFF
        else:
            continue
        if op == 2:
            yield reg, at, n
        at += n


def read_bit(path):
    """Header fields and the words of a .bit file."""
    raw, head = Path(path).read_bytes(), {}
    at = 2 + struct.unpack(">H", raw[:2])[0] + 2
    while True:
        key = chr(raw[at])
        if key == "e":
            n = struct.unpack(">I", raw[at + 1:at + 5])[0]
            return head, np.frombuffer(raw, ">u4", n // 4, at + 5).astype(np.uint32)
        n = struct.unpack(">H", raw[at + 1:at + 3])[0]
        head[key] = raw[at + 3:at + 3 + n].rstrip(b"\0").decode()
        at += 3 + n


def read_frames(words, part):
    """Frames of a complete configuration, after the checks that the chip itself makes."""
    addr, last = frame_addresses(part)
    c, frames = 0, None
    for reg, at, n in packets(words):
        w = words[at:at + n]
        if reg == REG["CRC"]:
            assert int(w[0]) == c, "checksum of the file is wrong"
            c = 0
            continue
        c = crc(reg, w.tolist(), c)
        if reg == REG["CMD"] and int(w[0]) == CMD["RCRC"]:
            c = 0
        if reg == REG["IDCODE"]:
            assert int(w[0]) & 0x0FFFFFFF == part["idcode"] & 0x0FFFFFFF, "file for another chip"
        if reg == REG["FDRI"] and n > WORDS:
            assert n == (len(addr) + 2 * len(last)) * WORDS, f"{n} words are not a complete configuration"
            f, keep, pos = w.reshape(-1, WORDS), [], 0
            ends = set(last)
            for i in range(len(addr)):
                keep.append(pos)
                pos += 3 if i in ends else 1
            frames = f[keep].copy()
            assert not np.delete(f, keep, 0).any(), "filling frames are not empty"
    return frames


def build_words(frames, part):
    """The register writes of a complete configuration, in the order that Vivado uses for this chip."""
    frames = frames.copy()
    frames[:, 50] = frames[:, 50] & 0xFFFFE000 | ecc(frames)
    _, last = frame_addresses(part)
    body, pad = [], np.zeros((2, WORDS), np.uint32)
    first = 0
    for l in last:
        body += [frames[first:l + 1], pad]
        first = l + 1
    body = np.concatenate(body).reshape(-1)
    out, c = [np.array([0xFFFFFFFF] * 8 + [0xBB, 0x11220044, 0xFFFFFFFF, 0xFFFFFFFF, 0xAA995566], np.uint32)], 0

    def nop(n=1):
        out.append(np.full(n, 0x20000000, np.uint32))

    def write(reg, *values):
        nonlocal c
        out.append(np.array([1 << 29 | 2 << 27 | REG.get(reg, reg) << 13 | len(values), *values], np.uint32))
        c = crc(REG.get(reg, reg), values, c)

    def check():
        nonlocal c
        out.append(np.array([1 << 29 | 2 << 27 | 1, c], np.uint32))
        c = 0

    nop()
    write("TIMER", 0), write("WBSTAR", 0), write("CMD", CMD["NULL"]), nop()
    write("CMD", CMD["RCRC"]), nop(2)
    c = 0
    write(19, 0)                                           # register without a name in the guide; Vivado writes zero
    write("COR0", 0x02003FE5), write("COR1", 0), write("IDCODE", part["idcode"] & 0x0FFFFFFF)
    write("CMD", CMD["SWITCH"]), nop()
    write("MASK", 0x401), write("CTL0", 0x501), write("MASK", 0), write("CTL1", 0), nop(8)
    write("FAR", 0), write("CMD", CMD["WCFG"]), nop()
    out.append(np.array([1 << 29 | 2 << 27 | REG["FDRI"] << 13, 2 << 29 | 2 << 27 | len(body)], np.uint32))
    out.append(body)
    c = crc(REG["FDRI"], body.tolist(), c)
    check(), nop(2)
    write("CMD", CMD["GRESTORE"]), nop()
    write("CMD", CMD["DGHIGH"]), nop(100)
    write("CMD", CMD["START"]), nop()
    write("FAR", 0x3BE0000), write("MASK", 0x501), write("CTL0", 0x501)
    check(), nop(2)
    write("CMD", CMD["DESYNC"]), nop(400)
    return np.concatenate(out)


def write_bit(path, words, name):
    t = time.localtime()
    field = lambda key, text: key.encode() + struct.pack(">H", len(text) + 1) + text.encode() + b"\0"
    head = bytes.fromhex("0009 0ff00ff00ff00ff000 0001".replace(" ", ""))
    head += field("a", f"{name};UserID=0XFFFFFFFF;Version=nextpnr") + field("b", "7z020clg400")
    head += field("c", time.strftime("%Y/%m/%d", t)) + field("d", time.strftime("%H:%M:%S", t))
    data = words.astype(">u4").tobytes()
    Path(path).write_bytes(head + b"e" + struct.pack(">I", len(data)) + data)


# ---------------------------------------------------------------------------------------------------- features
class Database:
    """Tiles of the chip and the bits of every feature, from the text files of Project X-Ray."""

    def __init__(self, root):
        root = Path(root)
        self.root = root if (root / PART).is_dir() else root / "zynq7"
        self.part = json.loads((self.root / PART / "part.json").read_text())
        self.grid = json.loads((self.root / "xc7z020" / "tilegrid.json").read_text())
        self.address, _ = frame_addresses(self.part)
        self.index = {a: i for i, a in enumerate(self.address)}
        self.required = (self.root / PART / "required_features.fasm").read_text()
        self.types = {}

    def features(self, kind):
        """{feature: (block, [(minor, bit, value), ...])} of a tile type, and the features that need no bits."""
        if kind not in self.types:
            table, silent = {}, set()
            for block, suffix in (("CLB_IO_CLK", ""), ("BLOCK_RAM", ".block_ram")):
                p = self.root / f"segbits_{kind.lower()}{suffix}.db"
                for line in p.read_text().splitlines() if p.exists() else ():
                    name, *bits = line.split()
                    name = re.sub(r"\[0*(\d+)\]$", r"[\1]", name.split(".", 1)[1])
                    table[name] = block, [(int(b.lstrip("!").split("_")[0]), int(b.split("_")[1]), b[0] != "!") for b in bits]
            p = self.root / f"ppips_{kind.lower()}.db"
            for line in p.read_text().splitlines() if p.exists() else ():
                name, what = line.split()
                if name.split(".", 1)[1] not in table:
                    silent.add(name.split(".", 1)[1])
            self.types[kind] = table, silent
        return self.types[kind]


LINE = re.compile(r"^([A-Z0-9_]+_X\d+Y\d+)\.([^\s\[=]+)(?:\[(\d+)(?::(\d+))?\])?(?:\s*=\s*(?:(\d+)'([bhd])([0-9A-Fa-f_]+)|(\d+)))?$")


def parse_fasm(text):
    """Yields (tile, feature) for every bit that the text asks to be one. INIT[63:0] = 64'b... becomes INIT[i]."""
    for line in text.splitlines():
        line = line.split("#")[0].split("{")[0].strip()
        if not line:
            continue
        m = LINE.match(line)
        if not m:
            raise ValueError(f"cannot read: {line[:100]}")
        tile, name, hi, lo, _, radix, digits, plain = m.groups()
        value = 1 if digits is None and plain is None else int(plain) if plain else int(digits.replace("_", ""), {"b": 2, "h": 16, "d": 10}[radix])
        if hi is None:
            if value:
                yield tile, name
            continue
        base = int(lo if lo is not None else hi)
        while value:
            i = (value & -value).bit_length() - 1
            yield tile, f"{name}[{base + i}]"
            value &= value - 1


def assemble(features, db):
    """Features -> frames. Two features that want different values of one bit are an error."""
    frames, zero = np.zeros((len(db.address), WORDS), np.uint32), {}
    unknown, count, silent = [], 0, 0
    for tile, name in features:
        t = db.grid[tile]
        table, pseudo = db.features(t["type"])
        if name not in table:
            if name in pseudo:
                silent += 1
            else:
                unknown.append(f"{tile}.{name}")
            continue
        block, bits = table[name]
        where = t["bits"][block]
        assert "alias" not in where, tile
        base, off = int(where["baseaddr"], 16), where["offset"]
        count += 1
        for minor, bit, value in bits:
            f, w, b = db.index[base + minor], off + bit // 32, bit % 32
            if value:
                frames[f, w] |= np.uint32(1 << b)
            else:
                zero[f, w, b] = f"{tile}.{name}"
    clash = [n for (f, w, b), n in zero.items() if frames[f, w] >> np.uint32(b) & 1]
    if unknown or clash:
        raise ValueError(f"{len(unknown)} unknown features {unknown[:5]}, {len(clash)} in conflict {clash[:5]}")
    return frames, dict(features=count, without_bits=silent)


def disassemble(frames, db):
    """Frames -> {tile: set of features whose bits all have their value}, and the number of bits that no feature explains."""
    found, rest = {}, frames.copy()
    rest[:, 50] &= np.uint32(0xFFFFE000)
    for tile, t in db.grid.items():
        for block, where in t["bits"].items():
            if "alias" in where:
                continue
            base, off = db.index.get(int(where["baseaddr"], 16)), where["offset"]
            part = frames[base:base + where["frames"], off:off + where["words"]]
            if not part.any():
                continue
            ones = {(int(f), int(w) * 32 + b) for f, w in zip(*np.nonzero(part)) for b in range(32) if part[f, w] >> np.uint32(b) & 1}
            table, _ = db.features(t["type"])
            for name, (k, bits) in table.items():
                if k == block and any(v for *_, v in bits) and all(((m, b) in ones) == v for m, b, v in bits):
                    found.setdefault(tile, set()).add(name)
                    for m, b, v in bits:
                        if v:
                            rest[base + m, off + b // 32] &= np.uint32(0xFFFFFFFF ^ 1 << b % 32)
    return found, int(np.bitwise_count(rest).sum())


# ---------------------------------------------------------------------------------------------------- command line
def write(fasm, bit, root):
    db = Database(root)
    frames, info = assemble(parse_fasm(Path(fasm).read_text() + "\n" + db.required), db)
    write_bit(bit, build_words(frames, db.part), "y8_overlay")
    print(f"{bit}: {info['features']:,} features, {int(np.bitwise_count(frames).sum()):,} bits set in {len(frames):,} frames")


def check(fasm, bit, root):
    """Read the file, find the features from the bits alone, and compare them with what place and route asked for."""
    db = Database(root)
    text = Path(fasm).read_text() + "\n" + db.required
    wanted = {(t, f) for t, f in parse_fasm(text) if any(v for *_, v in db.features(db.grid[t]["type"])[0].get(f, (0, ()))[1])}
    head, words = read_bit(bit)
    found, rest = disassemble(read_frames(words, db.part), db)
    found = {(t, f) for t, fs in found.items() for f in fs}
    print(f"{bit} ({head['a']}, {head['b']}, {head['c']}): {len(found):,} features, {len(wanted - found)} missing, "
          f"{len(found - wanted)} not asked for {sorted(found - wanted)[:3]}, {rest} bits without meaning")
    return len(wanted - found) + rest


def same(bit, root):
    """Take a file apart and build it again: header, checksums and error codes must come out as they were."""
    db = Database(root)
    _, words = read_bit(bit)
    again = build_words(read_frames(words, db.part), db.part)
    n = int((words != again).sum()) if len(words) == len(again) else max(len(words), len(again))
    print(f"{bit}: {len(words):,} words, {n} differ after a round trip")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("write", "check", "same"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--database", required=True, help="clone of github.com/openXC7/prjxray-db or f4pga/prjxray-db")
    a = ap.parse_args()
    sys.exit(bool(dict(write=write, check=check, same=same)[a.action](*a.files, a.database)))
