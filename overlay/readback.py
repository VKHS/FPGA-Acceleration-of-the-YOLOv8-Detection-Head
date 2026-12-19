"""Read a bitstream back into a netlist: configuration bits -> switches and cells -> Verilog.

    python overlay/readback.py overlay/y8head.bit build/readback.v --database prjxray-db

The result has the top level of overlay/rtl/y8_overlay.v and nothing but primitive operations: look-up tables, flip-flops, carry chains,
block RAMs, DSP slices, and the wires that the switches of the chip connect. sim/test_overlay.py runs it in the same test bench as the Verilog
sources. No file of synthesis, placement or routing is read, so the comparison covers all three and the bitstream writer as well.

How a connection is found: the database lists the wires of every tile, which wires of neighbouring tiles are one piece of metal, and the
switches. Wires that are one piece become a node (connected components). Every closed switch makes one node the driver of another. From an
input pin of a cell the drivers are followed backwards until an output pin or a constant is reached.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bitstream import Database, disassemble, read_bit, read_frames

CLOCK_CELLS = ("BUFHCE", "BUFGCTRL")
CASCADE = ("ACIN", "BCIN", "PCIN", "CARRYCASCIN", "MULTSIGNIN")          # pins that are wired to the DSP slice below


class Fabric:
    """Wires, nodes and switches of the chip, with the switches of one design closed."""

    def __init__(self, db, features):
        self.db, self.features = db, features
        self.tiles = list(db.grid)
        self.number = {t: i for i, t in enumerate(self.tiles)}
        self.kind = [db.grid[t]["type"] for t in self.tiles]
        self.info, self.index = {}, {}
        for k in set(self.kind):
            j = json.loads((db.root / f"tile_type_{k}.json").read_text())
            self.info[k] = j
            self.index[k] = {w: i for i, w in enumerate(j["wires"])}
        sizes = np.array([len(self.index[k]) for k in self.kind])
        self.offset = np.concatenate([[0], np.cumsum(sizes)])
        self._nodes()
        self._switches()
        self._pins()
        self.cache = {}

    def wire(self, tile, name):
        i = self.number[tile]
        return int(self.node[self.offset[i] + self.index[self.kind[i]][name]])

    def _nodes(self):
        """Wires of neighbouring tiles that are the same piece of metal."""
        x = np.array([self.db.grid[t]["grid_x"] for t in self.tiles])
        y = np.array([self.db.grid[t]["grid_y"] for t in self.tiles])
        at = np.full((y.max() + 1, x.max() + 1), -1)
        at[y, x] = np.arange(len(self.tiles))
        of_kind = defaultdict(list)
        for i, k in enumerate(self.kind):
            of_kind[k].append(i)
        names = {k: n for n, k in enumerate(self.info)}
        kind = np.array([names[k] for k in self.kind] + [-1])
        a, b = [], []
        for c in json.loads((self.db.root / "xc7z020" / "tileconn.json").read_text()):
            (ka, kb), (dx, dy) = c["tile_types"], c["grid_deltas"]
            if ka not in of_kind or kb not in of_kind or not c["wire_pairs"]:
                continue
            ta = np.array(of_kind[ka])
            nx, ny = x[ta] + dx, y[ta] + dy
            ok = (nx >= 0) & (ny >= 0) & (nx < at.shape[1]) & (ny < at.shape[0])
            ta, tb = ta[ok], at[ny[ok], nx[ok]]
            ok = kind[tb] == names[kb]
            ta, tb = ta[ok], tb[ok]
            wa = np.array([self.index[ka][w] for w, _ in c["wire_pairs"]])
            wb = np.array([self.index[kb][w] for _, w in c["wire_pairs"]])
            a.append((self.offset[ta][:, None] + wa[None]).ravel())
            b.append((self.offset[tb][:, None] + wb[None]).ravel())
        a, b, n = np.concatenate(a), np.concatenate(b), int(self.offset[-1])
        self.count, self.node = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)

    def _switches(self):
        """driver[node] = node that drives it: closed switches, and connections that are always there."""
        self.driver = np.full(self.count, -1, np.int64)
        dst, src = [], []
        always = {}
        for k in self.info:
            p = self.db.root / f"ppips_{k.lower()}.db"
            pairs = [l.split()[0].split(".")[1:] for l in p.read_text().splitlines() if l.endswith(" always")] if p.exists() else []
            # a multiplexer whose bits are all zero also selects an input
            pairs += [n.split(".") for n, (_, bits) in self.db.features(k)[0].items() if n.count(".") == 1 and not any(v for *_, v in bits)]
            if k.startswith("DSP_"):                           # 78 inputs per slice choose between a one, a zero and a wire; the database
                known = {n for n in self.db.features(k)[0]} | set(map(".".join, pairs))      # lists the bits of the first two, so no bit means the wire
                pairs += [(v["dst_wire"], v["src_wire"]) for v in self.info[k]["pips"].values() if f"{v['dst_wire']}.{v['src_wire']}" not in known]
            pairs = [(self.index[k][d], self.index[k][s]) for d, s in pairs if d in self.index[k] and s in self.index[k]]
            always[k] = np.array(pairs, np.int64).reshape(-1, 2)
        for i, k in enumerate(self.kind):
            if len(always[k]):
                dst.append(self.node[self.offset[i] + always[k][:, 0]])
                src.append(self.node[self.offset[i] + always[k][:, 1]])
        fixed = sum(map(len, dst))
        names = {k: {(p["dst_wire"], p["src_wire"]) for p in j["pips"].values()} for k, j in self.info.items()}
        for k, j in self.info.items():                         # some switches of the long wires work in both directions
            names[k] |= {(p["src_wire"], p["dst_wire"]) for p in j["pips"].values() if not int(p["is_directional"])}
        self.closed = Counter()
        for tile, fs in self.features.items():
            i = self.number[tile]
            k = self.kind[i]
            for f in fs:
                if f.count(".") == 1 and set(f.split(".")) <= self.index[k].keys():
                    d, s = f.split(".")
                    assert (d, s) in names[k], (tile, f)
                    dst.append([self.node[self.offset[i] + self.index[k][d]]])
                    src.append([self.node[self.offset[i] + self.index[k][s]]])
                    self.closed[k] += 1
        dst, src = np.concatenate(dst), np.concatenate(src)
        for lo, hi in ((0, fixed), (fixed, len(dst))):         # a closed switch wins over a fixed connection of the same node
            d, s = dst[lo:hi], src[lo:hi]
            o = np.lexsort((s, d))
            d, s = d[o], s[o]
            two = (d[1:] == d[:-1]) & (s[1:] != s[:-1])
            if lo and two.any():
                raise ValueError(f"{int(two.sum())} wires have two drivers, for example {self.name(int(d[:-1][two][0]))}")
            self.driver[d] = s

    def _pins(self):
        """Output pins of the cells, and the two constants."""
        self.source = {}
        direction = {}
        for i, k in enumerate(self.kind):
            for s in self.info[k]["sites"]:
                if s["type"] == "TIEOFF":
                    for pin, value in (("HARD0", "1'b0"), ("HARD1", "1'b1")):
                        self.source[int(self.node[self.offset[i] + self.index[k][s["site_pins"][pin]["wire"]]])] = value
                    continue
                if s["type"] not in direction:
                    j = json.loads((self.db.root / f"site_type_{s['type']}.json").read_text())
                    direction[s["type"]] = {p for p, v in j["site_pins"].items() if v["direction"] == "OUT"}
                out = direction[s["type"]]
                for pin, v in s["site_pins"].items():
                    if pin in out and v:
                        self.source[int(self.node[self.offset[i] + self.index[k][v["wire"]]])] = (self.tiles[i], s["name"], s["type"], pin)

    def name(self, node):
        w = int(np.flatnonzero(self.node == node)[0])
        i = int(np.searchsorted(self.offset, w, "right")) - 1
        return f"{self.tiles[i]}/{self.info[self.kind[i]]['wires'][w - int(self.offset[i])] if isinstance(self.info[self.kind[i]]['wires'], list) else list(self.index[self.kind[i]])[w - int(self.offset[i])]}"

    def trace(self, node):
        """What drives a node: an output pin, a constant, or None when nothing does."""
        seen = []
        while node not in self.cache:
            if node in self.source:
                self.cache[node] = self.source[node]
                break
            seen.append(node)
            if len(seen) > 500:
                raise ValueError(f"loop of switches at {self.name(node)}")
            n = int(self.driver[node])
            if n < 0:
                self.cache[node] = None
                break
            node = n
        for s in seen:
            self.cache[s] = self.cache[node]
        return self.cache[node]


class Netlist:
    def __init__(self, fabric):
        self.f, self.db = fabric, fabric.db
        self.lines, self.use = [], Counter()

    # ------------------------------------------------------------------ pins
    def site_of(self, tile, name, kind):
        k = self.f.kind[self.f.number[tile]]
        return next(s for s in self.f.info[k]["sites"] if s["name"] == name and s["type"] == kind)

    def pin(self, tile, site, pin):
        """Expression for an input pin."""
        v = site["site_pins"].get(pin)
        if not v:
            return "1'b1"
        if site["type"] == "DSP48E1" and pin.startswith(CASCADE) and self.idle_below(tile, site["name"]):
            return "1'b0"
        s = self.f.trace(self.f.wire(tile, v["wire"]))
        if s is None:                                          # no switch closed: the multiplexers of this chip then deliver a one
            return "1'b1"
        if isinstance(s, str):
            return s
        if s[2] in CLOCK_CELLS:
            return self.clock(s)
        return self.wire_name(s)

    def idle_below(self, tile, name):
        """The cascade of a DSP column runs through slices that the design does not use: nothing is configured there."""
        if name == "X0Y1":
            return not any(f.startswith("DSP48.DSP_0.") for f in self.f.features.get(tile, ()))
        kind, xy = tile.rsplit("_", 1)
        x, y = xy.split("Y")
        return not any(f.startswith("DSP48.DSP_1.") for f in self.f.features.get(f"{kind}_{x}Y{int(y) - 5}", ()))

    @staticmethod
    def wire_name(s):
        tile, site, kind, pin = s
        x = "r" if kind.startswith(("RAMB", "FIFO")) else {"SLICEL": "s", "SLICEM": "s", "DSP48E1": "d", "PS7": "ps"}.get(kind, kind.lower())
        return f"{x}_{tile.split('_')[-1]}_{site}_{pin}"

    def clock(self, s):
        """Clock buffers are wires here, provided that they are switched on for good."""
        tile, name, kind, _ = s
        site, fs = self.site_of(tile, name, kind), self.f.features.get(tile, ())
        at = f"{kind}.{kind}_{name}"
        level = lambda p: (self.pin(tile, site, p) == "1'b1") == (f"{at}.ZINV_{p}" in fs)
        assert f"{at}.IN_USE" in fs, s
        if kind == "BUFHCE":
            assert level("CE"), s
            return self.pin(tile, site, "I")
        pick = [i for i in (0, 1) if level(f"CE{i}") and level(f"S{i}")]
        assert pick == [0], (s, pick, [f for f in fs if f.startswith(at)], [self.pin(tile, site, p) for p in ("CE0", "S0", "CE1", "S1", "IGNORE0", "IGNORE1")])
        return self.pin(tile, site, "I0")

    # ------------------------------------------------------------------ cells
    def slice(self, tile, name, kind):
        site = self.site_of(tile, name, kind)
        pre = f"{kind}_{name[:2]}."
        fs = {f[len(pre):] for f in self.f.features.get(tile, ()) if f.startswith(pre)}
        p = lambda pin: self.pin(tile, site, pin)
        u = f"{tile.split('_')[-1]}_{name}"
        out, w = [], lambda n: f"w_{u}_{n}"
        init = {}
        for x in "ABCD":
            bits = 0
            for f in fs:
                if f.startswith(f"{x}LUT.INIT["):
                    bits |= 1 << int(f[10:-1])
            init[x] = bits
        clk = None
        if any(f in fs for x in "ABCD" for f in (f"{x}LUT.RAM", f"{x}LUT.SRL", f"{x}FFMUX.{x}X")) or any("FFMUX" in f for f in fs):
            clk = p("CLK")
        edge = "negedge" if "CLKINV" in fs else "posedge"
        assert "LATCH" not in fs
        ram = any(f"{x}LUT.RAM" in fs for x in "ABCD")
        srl = any(f"{x}LUT.SRL" in fs for x in "ABCD")
        we = p("CE" if "WEMUX.CE" in fs else "WE") if ram or srl else None
        wa = [p(f"D{i}") for i in range(1, 7)] if ram else None
        # data for memories: own pin, or handed down from the next row
        di = {}
        if ram or srl:
            di["D"] = p("DI")
            di["C"] = p("CI") if "CLUT.DI1MUX.CI" in fs else w("DMC31") if "CLUT.DI1MUX.DI_DMC31" in fs and "DLUT.SRL" in fs else di["D"]
            di["B"] = p("BI") if "BLUT.DI1MUX.BI" in fs else w("CMC31") if "BLUT.DI1MUX.DI_CMC31" in fs and "CLUT.SRL" in fs else di["D"]
            di["A"] = p("AI") if "ALUT.DI1MUX.AI" in fs else w("BMC31") if "ALUT.DI1MUX.BDI1_BMC31" in fs and "BLUT.SRL" in fs else di["B"]
        for x in "ABCD":
            a = [p(f"{x}{i}") for i in range(1, 7)]
            small = f"{x}LUT.SMALL" in fs
            if f"{x}LUT.RAM" in fs:
                self.use["LUT as memory"] += 1
                m = w(f"{x}ram")
                out.append(f"reg [63:0] {m} = 64'h{init[x]:016x};")
                if small:
                    adr = "{" + ", ".join(wa[4::-1]) + "}"
                    out.append(f"always @({edge} {clk}) if ({we}) begin {m}[{{1'b0, {adr}}}] <= {di[x]}; {m}[{{1'b1, {adr}}}] <= {p(x + 'X')}; end")
                else:
                    adr = "{" + ", ".join(wa[::-1]) + "}"
                    cond = we
                    if "WA7USED" in fs:
                        cond = f"{we} && {'' if x in 'AC' else '!'}{p('CX')}"
                    assert "WA8USED" not in fs
                    out.append(f"always @({edge} {clk}) if ({cond}) {m}[{adr}] <= {di[x]};")
                out.append(f"wire {w(x + 'O6')} = {m}[{{{', '.join(a[::-1])}}}];")
                out.append(f"wire {w(x + 'O5')} = {m}[{{1'b0, {', '.join(a[4::-1])}}}];")
            elif f"{x}LUT.SRL" in fs:
                self.use["LUT as shift register"] += 1
                one = sum((init[x] >> 2 * i & 1) << i for i in range(32))
                m = w(f"{x}srl")
                if small:
                    out.append(f"reg [15:0] {m}6 = 16'h{one >> 16:04x}, {m}5 = 16'h{one & 0xFFFF:04x};")
                    out.append(f"always @({edge} {clk}) if ({we}) begin {m}5 <= {{{m}5[14:0], {di[x]}}}; {m}6 <= {{{m}6[14:0], {p(x + 'X')}}}; end")
                    adr = "{" + ", ".join(a[4:0:-1]) + "}"
                    out.append(f"wire {w(x + 'O6')} = {m}6[{adr}], {w(x + 'O5')} = {m}5[{adr}], {w(x + 'MC31')} = {m}6[15];")
                else:
                    out.append(f"reg [31:0] {m} = 32'h{one:08x};")
                    out.append(f"always @({edge} {clk}) if ({we}) {m} <= {{{m}[30:0], {di[x]}}};")
                    adr = "{" + ", ".join(a[5:0:-1]) + "}"
                    out.append(f"wire {w(x + 'O6')} = {m}[{adr}], {w(x + 'O5')} = 1'b0, {w(x + 'MC31')} = {m}[31];")
            else:
                if init[x]:
                    self.use["LUT"] += 1
                full = "{" + ", ".join(a[::-1]) + "}"
                low = "{" + ", ".join(a[4::-1]) + "}"
                out.append(f"wire {w(x + 'O6')} = {table(init[x], 64, full)}, {w(x + 'O5')} = {table(init[x] & 0xFFFFFFFF, 32, low)};")
        if any(f.startswith(("PRECYINIT", "CARRY4")) or f.endswith((".XOR", ".CY")) for f in fs):
            self.use["CARRY4"] += 1
            start = p("CIN") if "PRECYINIT.CIN" in fs else p("AX") if "PRECYINIT.AX" in fs else "1'b1" if "PRECYINIT.C1" in fs else "1'b0"
            out.append(f"wire {w('CC0')} = {start};")           # one wire per bit: as a vector the chain would look like a loop to the simulator
            for i, x in enumerate("ABCD"):
                d = w(x + "O5") if f"CARRY4.{x}CY0" in fs else p(x + "X")
                out.append(f"wire {w(f'CC{i + 1}')} = {w(x + 'O6')} ? {w(f'CC{i}')} : {d}, {w(f'XO{i}')} = {w(x + 'O6')} ^ {w(f'CC{i}')};")
        need = lambda n: any(f.endswith(n) for f in fs)
        if need(".F7") or need(".F8"):
            self.use["MUXF7/F8"] += 1
            out.append(f"wire {w('F7A')} = {p('AX')} ? {w('AO6')} : {w('BO6')}, {w('F7B')} = {p('CX')} ? {w('CO6')} : {w('DO6')};")
            if need(".F8"):
                out.append(f"wire {w('F8')} = {p('BX')} ? {w('F7A')} : {w('F7B')};")
        ce = p("CE") if "CEUSEDMUX" in fs else "1'b1"
        sr = p("SR") if "SRUSEDMUX" in fs else "1'b0"

        def pick(x, what, i):
            return {"O5": w(x + "O5"), "O6": w(x + "O6"), "XOR": w(f"XO{i}"), "CY": w(f"CC{i + 1}"), "F7": w("F7A" if x in "AB" else "F7B"), "F8": w("F8"),
                    f"{x}5Q": w(x + "5Q"), f"{x}X": None, "MC31": w("AMC31")}[what]

        def ff(q, d, key):
            self.use["flip-flop"] += 1
            first, reset = int(f"{key}.ZINI" not in fs), int(f"{key}.ZRST" not in fs)
            out.append(f"reg {q} = 1'b{first};")
            if "FFSYNC" in fs or sr == "1'b0":
                out.append(f"always @({edge} {clk}) if ({sr}) {q} <= 1'b{reset}; else if ({ce}) {q} <= {d};")
            else:
                out.append(f"always @({edge} {clk} or posedge {sr}) if ({sr}) {q} <= 1'b{reset}; else if ({ce}) {q} <= {d};")

        me = lambda pin: self.wire_name((tile, name, kind, pin))
        for i, x in enumerate("ABCD"):
            five = [f for f in (f"{x}5FFMUX.IN_A", f"{x}5FFMUX.IN_B") if f in fs]
            if five:
                ff(w(x + "5Q"), w(x + "O5") if five == [f"{x}5FFMUX.IN_A"] else p(x + "X"), f"{x}5FF")
            mux = [f.split(".")[1] for f in fs if f.startswith(f"{x}FFMUX.")]
            assert len(mux) <= 1, (tile, name, mux)
            if mux:
                ff(me(x + "Q"), p(x + "X") if mux[0] == f"{x}X" else pick(x, mux[0], i), f"{x}FF")
            else:
                out.append(f"wire {me(x + 'Q')} = 1'b0;")
            mux = [f.split(".")[1] for f in fs if f.startswith(f"{x}OUTMUX.")]
            assert len(mux) <= 1, (tile, name, mux)
            out.append(f"wire {me(x + 'MUX')} = {pick(x, mux[0], i) if mux else chr(49) + chr(39) + 'b0'};")
            out.append(f"wire {me(x)} = {w(x + 'O6')};")
        if any("CARRY4" in f or "PRECYINIT" in f for f in fs):
            out.append(f"wire {me('COUT')} = {w('CC4')};")
        elif "COUT" in self.wanted_slices.get((tile, name), ()):
            out.append(f"wire {me('COUT')} = 1'b0;")
        self.lines += [f"// {tile} {kind} {name}", *out]

    def memory(self, tile, half):
        """One half of a block RAM. A 36 Kb memory is two halves whose address pins carry the same signals."""
        kind = "FIFO18E1" if half == 0 else "RAMB18E1"
        site = self.site_of(tile, f"X0Y{half}", kind)
        pre = f"RAMB18_Y{half}."
        fs = {f[len(pre):] for f in self.f.features.get(tile, ()) if f.startswith(pre)}
        self.use["RAMB18"] += 1
        alias = {"REGCEAREGCE": "REGCE", "RSTRAMARSTRAM": "RST", "RSTREGARSTREG": "RSTREG", "CLKARDCLK": "RDCLK", "CLKBWRCLK": "WRCLK", "ENARDEN": "RDEN", "ENBWREN": "WREN"} if half == 0 else {}
        p = lambda n: self.pin(tile, site, n if n in site["site_pins"] else alias[n])
        bus = lambda n, hi: "{" + ", ".join(p(f"{n}{i}") for i in range(hi, -1, -1)) + "}"
        width = lambda k: next((int(f.rsplit("_", 1)[1]) for f in fs if f.startswith(k)), 1)
        sdp_r, sdp_w = "SDP_READ_WIDTH_36" in fs, "SDP_WRITE_WIDTH_36" in fs
        ra, rb, wa, wb = width("READ_WIDTH_A"), width("READ_WIDTH_B"), width("WRITE_WIDTH_A"), width("WRITE_WIDTH_B")
        assert not any(f.startswith("FIFO_MODE") for f in fs)
        mode = lambda k: "READ_FIRST" if f"WRITE_MODE_{k}_READ_FIRST" in fs else "NO_CHANGE" if f"WRITE_MODE_{k}_NO_CHANGE" in fs else "WRITE_FIRST"
        inv = lambda n: "" if f"ZINV_{n}" in fs else "!"
        vector = lambda n, size: "".join("0" if f"Z{n}[{i}]" in fs else "1" for i in range(size - 1, -1, -1))
        data = [0] * 64
        par = [0] * 8
        for f in fs:
            if f.startswith("INIT_") and f[5] != "A" or f.startswith("INIT_A") and f[7:8] == "[":
                data[int(f[5:7], 16)] |= 1 << int(f[8:-1])
            elif f.startswith("INITP_"):
                par[int(f[6:8], 16)] |= 1 << int(f[9:-1])
        whole, pars = sum(v << 256 * i for i, v in enumerate(data)), sum(v << 256 * i for i, v in enumerate(par))
        u = f"{tile.split('_')[-1]}_Y{half}"
        me = lambda pin: self.wire_name((tile, f"X0Y{half}", kind, pin))
        for n, hi in (("DOADO", 15), ("DOPADOP", 1), ("DOBDO", 15), ("DOPBDOP", 1)):
            self.lines.append(f"wire [{hi}:0] m_{u}_{n};")
        self.lines.append(f"y8_rb_ram #(.RA({36 if sdp_r else ra}), .RB({rb}), .WA({wa}), .WB({36 if sdp_w else wb}), .SDP_R({int(sdp_r)}), .SDP_W({int(sdp_w)}), .UPPER({half}), "
                          f".MODE_A(\"{mode('A')}\"), .MODE_B(\"{mode('B')}\"), .DOA_REG({int('DOA_REG' in fs)}), .DOB_REG({int('DOB_REG' in fs)}), "
                          f".SRVAL_A(18'b{vector('SRVAL_A', 18)}), .SRVAL_B(18'b{vector('SRVAL_B', 18)}), .INIT(16384'h{whole:x}), .INITP(2048'h{pars:x})) m_{u} (")
        self.lines.append(f"  .clka({inv('CLKARDCLK')}{p('CLKARDCLK')}), .ena({inv('ENARDEN')}{p('ENARDEN')}), .wea({bus('WEA', 3)}), .adra({bus('ADDRARDADDR', 13)}),")
        self.lines.append(f"  .dia({bus('DIADI', 15)}), .dipa({bus('DIPADIP', 1)}), .rsta({inv('RSTRAMARSTRAM')}{p('RSTRAMARSTRAM')}), .cea({p('REGCEAREGCE')}), .rra({inv('RSTREGARSTREG')}{p('RSTREGARSTREG')}),")
        self.lines.append(f"  .clkb({inv('CLKBWRCLK')}{p('CLKBWRCLK')}), .enb({inv('ENBWREN')}{p('ENBWREN')}), .web({bus('WEBWE', 7)}), .adrb({bus('ADDRBWRADDR', 13)}),")
        self.lines.append(f"  .dib({bus('DIBDI', 15)}), .dipb({bus('DIPBDIP', 1)}), .rstb({inv('RSTRAMB')}{p('RSTRAMB')}), .ceb({p('REGCEB')}), .rrb({inv('RSTREGB')}{p('RSTREGB')}),")
        self.lines.append(f"  .doa(m_{u}_DOADO), .dopa(m_{u}_DOPADOP), .dob(m_{u}_DOBDO), .dopb(m_{u}_DOPBDOP));")
        self.memories.add((tile, half))

    def memory_pins(self):
        """Names under which the outputs of block RAMs are used: pins of the 18 Kb halves or of the 36 Kb site, the same silicon."""
        out = []
        for (tile, name, kind), pins in sorted(self.wanted.items()):
            if not kind.startswith(("RAMB", "FIFO")):
                continue
            t = tile.split("_")[-1]
            for pin in sorted(pins):
                base, i = pin.rstrip("0123456789"), int(pin[len(pin.rstrip("0123456789")):] or 0)
                base = {"DO": "DOADO", "DOP": "DOPADOP"}.get(base, base)
                if kind == "RAMBFIFO36E1":
                    half, i = i & 1, i >> 1
                else:
                    half = int(name[-1])
                assert base in ("DOADO", "DOPADOP", "DOBDO", "DOPBDOP"), (kind, pin)
                out.append(f"wire {self.wire_name((tile, name, kind, pin))} = m_{t}_Y{half}_{base}[{i}];")
        return out

    def dsp(self, tile, name):
        site = self.site_of(tile, name, "DSP48E1")
        pre = f"DSP48.DSP_{name[-1]}."
        fs = {f[len(pre):] for f in self.f.features.get(tile, ()) if f.startswith(pre)}
        self.use["DSP48E1"] += 1
        p = lambda n: self.pin(tile, site, n)
        bus = lambda n, hi: "{" + ", ".join(p(f"{n}{i}") for i in range(hi, -1, -1)) + "}"
        has = lambda n: n in fs or f"{n}[0]" in fs
        z = lambda n: int(not has("Z" + n))
        inverted = lambda n, size: "".join("0" if f"ZIS_{n}_INVERTED[{i}]" in fs else "1" for i in range(size - 1, -1, -1))
        assert not any(f.startswith(("USE_SIMD", "SEL_", "AUTORESET", "PATTERN")) for f in fs), sorted(fs)
        reg = lambda n: 0 if has(f"{n}REG_0") else 2 if has(f"{n}REG_2") else 1
        u = f"{tile.split('_')[-1]}_{name}"
        self.lines.append(f"wire [47:0] d_{u}_P, d_{u}_PCOUT; wire [29:0] d_{u}_ACOUT; wire [17:0] d_{u}_BCOUT;")
        self.lines.append(f"y8_rb_dsp #(.AREG({reg('A')}), .BREG({reg('B')}), .ACASC({reg('A') if reg('A') < 2 or has('ZAREG_2_ACASCREG_1') else 1}), .BCASC({reg('B') if reg('B') < 2 or has('ZBREG_2_BCASCREG_1') else 1}), "
                          f".CREG({z('CREG')}), .DREG({z('DREG')}), .ADREG({z('ADREG')}), .MREG({z('MREG')}), .PREG({z('PREG')}), .OPREG({z('OPMODEREG')}), .ALREG({z('ALUMODEREG')}), .INREG({z('INMODEREG')}), "
                          f".CIREG({z('CARRYINREG')}), .CSREG({z('CARRYINSELREG')}), .DPORT({int(has('USE_DPORT'))}), .ACIN_USED({int(has('A_INPUT'))}), .BCIN_USED({int(has('B_INPUT'))}), "
                          f".INV_OP(7'b{inverted('OPMODE', 7)}), .INV_AL(4'b{inverted('ALUMODE', 4)}), .INV_IN(5'b{inverted('INMODE', 5)}), .INV_CI(1'b{int(not has('ZIS_CARRYIN_INVERTED'))})) d_{u} (")
        self.lines.append(f"  .clk({'' if has('ZIS_CLK_INVERTED') else '!'}{p('CLK')}), .a({bus('A', 29)}), .b({bus('B', 17)}), .c({bus('C', 47)}), .d({bus('D', 24)}),")
        self.lines.append(f"  .acin({bus('ACIN', 29)}), .bcin({bus('BCIN', 17)}), .pcin({bus('PCIN', 47)}), .op({bus('OPMODE', 6)}), .al({bus('ALUMODE', 3)}), .in({bus('INMODE', 4)}),")
        self.lines.append(f"  .ci({p('CARRYIN')}), .cs({bus('CARRYINSEL', 2)}), " + ", ".join(f".{n.lower()}({p(n)})" for n in ("CEA1", "CEA2", "CEB1", "CEB2", "CEC", "CED", "CEAD", "CEM", "CEP", "CECTRL", "CEALUMODE", "CEINMODE", "CECARRYIN")) + ",")
        self.lines.append("  " + ", ".join(f".{n.lower()}({p(n)})" for n in ("RSTA", "RSTB", "RSTC", "RSTD", "RSTM", "RSTP", "RSTCTRL", "RSTALUMODE", "RSTINMODE", "RSTALLCARRYIN")) + ",")
        self.lines.append(f"  .p(d_{u}_P), .pcout(d_{u}_PCOUT), .acout(d_{u}_ACOUT), .bcout(d_{u}_BCOUT));")
        for pin in sorted(self.wanted.get((tile, name, "DSP48E1"), ())):
            base, i = pin.rstrip("0123456789"), pin[len(pin.rstrip("0123456789")):]
            self.lines.append(f"wire {self.wire_name((tile, name, 'DSP48E1', pin))} = d_{u}_{base}[{i}];")

    def processor(self, tile, site):
        """The pins of the PS7 block that tb/ps7_model.v knows, gathered into buses."""
        model = (Path(__file__).resolve().parents[1] / "tb" / "ps7_model.v").read_text().split("module PS7 (")[1].split(");")[0]
        ports, out = [], []
        kind, size = None, 1
        for word in model.replace(",", " ").split():
            if word in ("input", "output"):
                kind, size = word, 1
            elif word.startswith("["):
                size = int(word[1:].split(":")[0]) + 1
            elif word != "wire":
                ports.append((kind, word, size))
        link = []
        for kind, n, size in ports:
            pins = [n if size == 1 else f"{n}{i}" for i in range(size)]
            if kind == "input":
                link.append(f".{n}({{{', '.join(self.pin(tile, site, q) for q in reversed(pins))}}})")
            else:
                out.append(f"wire [{size - 1}:0] p_{n};")
                out += [f"wire {self.wire_name((tile, site['name'], 'PS7', q))} = p_{n}[{i}];" for i, q in enumerate(pins)]
                link.append(f".{n}(p_{n})")
        self.ps_pins = self.processor_inputs(tile, site)
        self.known = {q for kind, n, size in ports if kind == "output" for q in ([n] if size == 1 else [f"{n}{i}" for i in range(size)])}
        self.lines += [*out, "PS7 u_ps7 (" + ",\n    ".join(link) + ");"]

    def processor_inputs(self, tile, site):
        """What every input pin of the PS7 block is connected to. A wire that no switch drives is high."""
        outs, pins = self.out_pins("PS7"), {}
        for q, v in site["site_pins"].items():
            if q not in outs and v and (q.startswith("DDRARB") or not q.startswith(("TEST", "DEBUGSELECT", "DDR", "MIO", "PS"))):   # no test or package pins
                s = self.f.trace(self.f.wire(tile, v["wire"]))
                pins[q] = "open" if s is None else s if isinstance(s, str) else "signal"
        count = Counter(v.replace("1'b", "constant ") for v in pins.values())
        bus = Counter(q.rstrip("0123456789") for q, v in pins.items() if v in ("open", "1'b1"))
        return dict(count, high=dict(bus))

    # ------------------------------------------------------------------ the design
    def build(self, leds):
        """Start at the processor's input pins and the LEDs and collect every cell that they depend on."""
        self.wanted, self.memories = defaultdict(set), set()
        tile = next(t for t in self.f.tiles if self.db.grid[t]["type"] == "PSS2")
        ps = self.site_of(tile, "X0Y0", "PS7")
        # first pass: which output pins are used at all
        todo, seen = [(tile, "X0Y0", "PS7")], set()
        led = []
        for t, pin in leds:
            site = self.site_of(t, pin, "OLOGICE3")
            fs = self.f.features.get(t, ())
            cell = "OLOGIC_Y1" if pin == "X0Y0" else "OLOGIC_Y0"           # the database counts pads modulo 2, these tiles start at an odd one
            assert {f"{cell}.OMUX.D1", f"{cell}.OQUSED"} <= set(fs), (t, pin, fs)
            led.append((t, site))
            todo.append((t, pin, "OLOGICE3"))
        while todo:
            cell = todo.pop()
            if cell in seen:
                continue
            seen.add(cell)
            for s in self.inputs(*cell):
                self.wanted[s[:3]].add(s[3])
                todo.append(s[:3])
        self.wanted_slices = {k[:2]: v for k, v in self.wanted.items()}
        self.processor(tile, ps)
        missing = self.wanted[(tile, "X0Y0", "PS7")] - self.known
        assert not missing, f"the model of PS7 lacks {sorted(missing)[:10]}"
        self.lines.append("assign led = {" + ", ".join(self.pin(t, s, "D1") for t, s in reversed(led)) + "};")
        mem = set()
        for t, name, kind in sorted(seen):
            if kind.startswith("SLICE"):
                self.slice(t, name, kind)
            elif kind == "DSP48E1":
                self.dsp(t, name)
            elif kind in ("RAMB18E1", "FIFO18E1"):
                mem.add((t, int(name[-1])))
            elif kind == "RAMBFIFO36E1":                       # the pins of the 36 Kb site are also those of its halves
                mem |= {(t, h) for h in (0, 1) if f"RAMB18_Y{h}.IN_USE" in self.f.features[t]}
        for t, half in sorted(mem):
            self.memory(t, half)
        self.lines += self.memory_pins()
        return "\n".join(["// Read back from the configuration bits by overlay/readback.py.", "module y8_overlay (output wire [3:0] led);", *self.lines, "endmodule", ""])

    def inputs(self, tile, name, kind):
        """Output pins that the input pins of a cell are connected to."""
        if kind in CLOCK_CELLS:
            return []
        if kind == "PS7":
            model = (Path(__file__).resolve().parents[1] / "tb" / "ps7_model.v").read_text()
            names = [p for p in self.site_of(tile, name, kind)["site_pins"] if p.rstrip("0123456789") in model or p in model]
            site = self.site_of(tile, name, kind)
        elif kind == "RAMBFIFO36E1":
            return self.inputs(tile, "X0Y0", "FIFO18E1") + self.inputs(tile, "X0Y1", "RAMB18E1")
        else:
            site = self.site_of(tile, name, kind)
            names = site["site_pins"]
            if kind == "OLOGICE3":
                names = ["D1"]
        out = []
        outs = self.out_pins(kind)
        for n in names:
            v = site["site_pins"][n]
            if n in outs or not v or n in CASCADE[3:] or kind == "DSP48E1" and n.startswith(CASCADE) and self.idle_below(tile, name):
                continue
            s = self.f.trace(self.f.wire(tile, v["wire"]))
            if isinstance(s, tuple) and s[2] not in CLOCK_CELLS:
                out.append(s)
        return out

    _outs = {}

    def out_pins(self, kind):
        if kind not in self._outs:
            j = json.loads((self.db.root / f"site_type_{kind}.json").read_text())
            self._outs[kind] = {p for p, v in j["site_pins"].items() if v["direction"] == "OUT"}
        return self._outs[kind]


def table(bits, size, address):
    """Look-up table as an expression; constants stay constants."""
    if bits == 0:
        return "1'b0"
    if bits == (1 << size) - 1:
        return "1'b1"
    return f"1'({size}'h{bits:x} >> {address})"


def readback(bit, database, out, leds):
    db = Database(database)
    _, words = read_bit(bit)
    features, rest = disassemble(read_frames(words, db.part), db)
    f = Fabric(db, features)
    n = Netlist(f)
    text = n.build(leds)
    Path(out).write_text(text)
    n.use["clock buffer"] = len({s for s in f.source.values() if isinstance(s, tuple) and s[2] in CLOCK_CELLS and any(x.startswith(f"{s[2]}.{s[2]}_{s[1]}.IN_USE") for x in features.get(s[0], ()))})
    return dict(bits_without_meaning=rest, switches=sum(f.closed.values()), cells=dict(n.use), processor_inputs=n.ps_pins)


LEDS = [("RIOI3_TBYTETERM_X73Y87", "X0Y0"), ("RIOI3_TBYTETERM_X73Y87", "X0Y1"), ("RIOI3_TBYTESRC_X73Y107", "X0Y0"), ("RIOI3_X73Y103", "X0Y1")]    # R14, P14, N16, M14

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bit")
    ap.add_argument("out")
    ap.add_argument("--database", required=True)
    a = ap.parse_args()
    print(json.dumps(readback(a.bit, a.database, a.out, LEDS), indent=1))
