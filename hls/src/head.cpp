// The feature-to-box accelerator in HLS C++.
//
//   s_in --> [load: configuration, requantiser words, SiLU table, weights]
//        --> feed (line buffer, window, 9 x NI x NO packed MAC array)  --> post (requantise, SiLU table) --> sink --> m_out
//
// `feed` is one pipelined loop that does, in every clock, at most one line-buffer write and one MAC step. The loader
// and the MAC controller are two small state machines inside that loop, coupled only by the pixel counts q and p, so
// the input may stall without stopping the arithmetic and marked pixels are skipped at one clock each.
#include "y8hls/head.h"

typedef uN<8> u8;
typedef sN<8> i8;
typedef uN<14> pix_t;

struct Group {              // NO accumulated sums of one output pixel
    sN<ACC_W> sum[NO];
    uN<7> co;
    bool last;              // last group of the pixel
    uN<8> x, y;             // column and row of the pixel (of use up to 128 x 128: the marks and the decoder)
    bool end;               // end of the layer: carries no data
};
struct Codes {              // the same after the requantiser: table outputs or logits
    sN<LOGIT_W> v[NO];
    uN<7> co;
    bool last;
    uN<8> x, y;
    bool end;
};

static const uN<EXP_W> EXP_TABLE[256] = {
#include "y8hls/exp_table.inc"
};

// ------------------------------------------------------------------ one DSP48E1: two products with a common factor
// ad = w1 * 2^17 + w0 uses the 25-bit pre-adder; |w| <= 127 keeps it in range. Two such products add up in the cascade
// before the lower 17-bit field can overflow: 2 * 127 * 255 = 64770 < 2^16.
static sN<48> mul2(i8 w1, i8 w0, u8 x) {
#pragma HLS INLINE
    const sN<25> ad = sN<25>(int32_t(w1) * (1 << 17) + int32_t(w0));
    const sN<9> b = sN<9>(int32_t(x));
#if defined(__SYNTHESIS__)
    const sN<48> m = ad * b;
#pragma HLS BIND_OP variable=m op=mul impl=dsp latency=3
    return m;
#else
    return sN<48>(int64_t(ad) * int64_t(b));
#endif
}
static void split2(sN<48> p, sN<18> &hi, sN<17> &lo) {
#pragma HLS INLINE
    const int64_t v = int64_t(p);
    const int64_t l = int64_t(uint64_t(v) << 47) >> 47;   // sign-extended field [16:0]
    lo = sN<17>(l);
    hi = sN<18>((v - l) >> 17);                          // the borrow of a negative low field goes back
}

// ------------------------------------------------------------------ MAC array: 9*NI inputs, NO outputs, one clock
static void mac_array(const u8 x[NK][NI], const i8 w[NO][NI][NK], sN<ACC_W> sum[NO]) {
#pragma HLS INLINE
PAIR:
    for (int o = 0; o < NO; o += 2) {
#pragma HLS UNROLL
        int32_t hi = 0, lo = 0;
    CHAIN:
        for (int j = 0; j < NK * NI; j += 2) {
#pragma HLS UNROLL
            const int ka = j / NI, ia = j % NI, kb = (j + 1) / NI, ib = (j + 1) % NI;
            const sN<48> p = mul2(w[o + 1][ia][ka], w[o][ia][ka], x[ka][ia]) + mul2(w[o + 1][ib][kb], w[o][ib][kb], x[kb][ib]);
            sN<18> h;
            sN<17> l;
            split2(p, h, l);
            hi += int32_t(h);
            lo += int32_t(l);
        }
        sum[o] = sN<ACC_W>(lo);
        sum[o + 1] = sN<ACC_W>(hi);
    }
}

static bool marked(const word_t plane[128], pix_t p) {
#pragma HLS INLINE
    return (uint64_t(plane[int(p) >> 6]) >> (int(p) & 63)) & 1;
}

// ------------------------------------------------------------------ feed
static void feed(const Layer c, const i8 wmem[WDEPTH][NO][NI][NK], const word_t M[128], const word_t D[128],
                 hls::stream<axis_t> &s_in, hls::stream<Group> &out) {
    static u8 lb[4][3][LDEPTH][NI];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb complete dim=2
#pragma HLS ARRAY_RESHAPE variable=lb complete dim=4
#pragma HLS BIND_STORAGE variable=lb type=ram_s2p impl=bram
    const int W = c.w, H = c.h, CI = c.ci, N = W * H;
    const int S = c.k1 ? (CI + 8) / 9 : CI;                // MAC steps per output group
    const int lead = c.k1 ? 1 : W + 2;                     // pixels that must be in before the centre pixel can start
    // loader: pixel q at (lx, ly), word lj; bank row lr, bank column lc, base address lb0
    int q = 0, lx = 0, lj = 0, lr = 0, lc = 0, lb0 = 0, room = 3 * W;
    // controller: pixel p at (cx, cy), group co, step ci, weight address wa
    int p = 0, cx = 0, cy = 0, cr = 0, cc = 0, cb0 = 0, co = 0, ci = 0, wa = 0;
    int seen[4] = {0, 0, 0, 0};   // q as it was 1..4 clocks ago: a pixel counts once its write has left the pipeline
#pragma HLS ARRAY_PARTITION variable=seen complete
    sN<ACC_W> acc[NO] = {};
#pragma HLS ARRAY_PARTITION variable=acc complete
CLOCK:
    while (p < N) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=6400 max=1280000
#pragma HLS DEPENDENCE variable=lb inter false
#pragma HLS DEPENDENCE variable=lb intra false
        const int qv = seen[3];
        const bool ready = qv >= N || qv >= p + lead;
        const bool space = q < N && (c.k1 ? q < p + 16 : q < room);
        const bool active = (c.gate == GATE_ALL || marked(c.gate == GATE_CELLS ? M : D, p)) && !(c.s2 && ((cx | cy) & 1));

        // ---- one MAC step
        if (active && ready) {
            u8 x[NK][NI];
#pragma HLS ARRAY_PARTITION variable=x complete dim=0
            for (int k = 0; k < NK; k++) {
#pragma HLS UNROLL
                const int dr = k / 3, dc = k % 3;
                const int r = c.k1 ? dr : (cr + dr + 3) & 3;
                const int b = c.k1 ? dc : (cc + dc + 2) % 3;
                int a = c.k1 ? ((p & 15) << 3) + ci : cb0 + ci;  // a neighbour column may sit in the next base
                if (!c.k1 && dc == 0 && cc == 0) a -= CI;
                if (!c.k1 && dc == 2 && cc == 2) a += CI;
                const bool off = !c.k1 && ((dr == 0 && cy == 0) || (dr == 2 && cy == H - 1) || (dc == 0 && cx == 0) ||
                                           (dc == 2 && cx == W - 1));
                for (int i = 0; i < NI; i++) {
#pragma HLS UNROLL
                    x[k][i] = off ? u8(c.zx) : lb[r][b][a & (LDEPTH - 1)][i];
                }
            }
            sN<ACC_W> s[NO];
#pragma HLS ARRAY_PARTITION variable=s complete
            mac_array(x, wmem[wa], s);
            Group g;
            for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                acc[o] = ci == 0 ? s[o] : sN<ACC_W>(acc[o] + s[o]);
                g.sum[o] = acc[o];
            }
            g.co = co;
            g.last = co == int(c.co) - 1;
            g.x = cx & 255;
            g.y = cy & 255;
            g.end = false;
            if (ci == S - 1) out.write(g);
        }

        seen[3] = seen[2];
        seen[2] = seen[1];
        seen[1] = seen[0];
        seen[0] = q;

        // ---- one line-buffer write (or one absent pixel)
        bool next_q = false;
        if (space) {
            if (c.compact && !marked(c.k1 ? M : D, q)) {
                next_q = true;
            } else if (!s_in.empty()) {
                const word_t d = s_in.read().data;
                const int r = c.k1 ? (lj % 9) / 3 : lr, b = c.k1 ? (lj % 9) % 3 : lc;
                const int a = c.k1 ? ((q & 15) << 3) + lj / 9 : lb0 + lj;
                for (int i = 0; i < NI; i++) {
#pragma HLS UNROLL
                    lb[r][b][a][i] = byte_of(d, i);
                }
                if (lj == CI - 1) next_q = true;
                else lj++;
            }
        }
        if (next_q) {
            lj = 0;
            q++;
            if (lx == W - 1) { lx = 0; lc = 0; lb0 = 0; lr = (lr + 1) & 3; }
            else { lx++; if (lc == 2) { lc = 0; lb0 += CI; } else lc++; }
        }

        // ---- advance the controller
        bool next_p = !active;
        if (active && ready) {
            wa++;
            if (ci == S - 1) {
                ci = 0;
                if (co == int(c.co) - 1) { co = 0; wa = 0; next_p = true; }
                else co++;
            } else ci++;
        }
        if (next_p) {
            p++;
            if (cx == W - 1) { cx = 0; cc = 0; cb0 = 0; cy++; cr = (cr + 1) & 3; room += W; }
            else { cx++; if (cc == 2) { cc = 0; cb0 += CI; } else cc++; }
        }
    }
DRAIN:
    while (q < N) {  // pixels behind the last marked one still have to leave the stream
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=51200
        if (c.compact && !marked(c.k1 ? M : D, q)) { q++; continue; }
        s_in.read();
        if (lj == CI - 1) { lj = 0; q++; } else lj++;
    }
    Group e;
    for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
        e.sum[o] = 0;
    }
    e.co = 0;
    e.last = false;
    e.x = 0;
    e.y = 0;
    e.end = true;
    out.write(e);
}

// ------------------------------------------------------------------ post: requantiser and SiLU table, NO lanes
static void post(const Layer c, const sN<32> bias[GDEPTH][NO], const uN<16> mul[GDEPTH][NO],
                 const uN<4> shift[GDEPTH][NO], const u8 table[NO][512][4], hls::stream<Group> &in, hls::stream<Codes> &out) {
GROUP:
    while (true) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=6400 max=128000
        const Group g = in.read();
        Codes y;
        for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
            const sN<ACC_W> acc = sN<ACC_W>(g.sum[o] + sN<ACC_W>(bias[g.co][o]));
            const int sh = 16 + int(shift[g.co][o]);
            // 25 x 18 multiplier with the rounding constant on the post-adder, then an arithmetic shift
            const sN<48> t = sN<48>(int64_t(acc) * int64_t(mul[g.co][o]) + (int64_t(1) << (sh - 1)));
            const int64_t r = int64_t(t) >> sh;
            if (c.lut) {
                const int idx = int(sat<IDX_W>(r)) + (1 << (IDX_W - 1));
                y.v[o] = table[o][idx >> 2][idx & 3];
            } else {
                y.v[o] = c.sink == SINK_BOX ? sN<LOGIT_W>(sat<LOGIT_W>(r)) : sN<LOGIT_W>(sat<8>(r));
            }
        }
        y.co = g.co;
        y.last = g.last;
        y.x = g.x;
        y.y = g.y;
        y.end = g.end;
        out.write(y);
        if (g.end) break;
    }
}

// ------------------------------------------------------------------ expected value of one box side
// dist = floor((2^(F+1) * N + D) / (2 D)), N = sum(i * e_i), D = sum(e_i): a restoring divider of 4 + F stages.
static uN<4 + FRAC> quotient(uN<21> N, uN<17> D) {
#pragma HLS INLINE
    int64_t a = (int64_t(N) << (FRAC + 1)) + int64_t(D);
    const int64_t b = int64_t(D) << 1;
    int qv = 0;
    for (int i = 3 + FRAC; i >= 0; i--) {
#pragma HLS UNROLL
        if (a >= (b << i)) { a -= b << i; qv |= 1 << i; }
    }
    return uN<4 + FRAC>(qv);
}

struct Candidate { uN<7> x, y, cls; sN<8> score; };

// ------------------------------------------------------------------ sink: features, class filter or box decoder
static void sink(const Layer c, Candidate list[MAX_CAND], uN<11> &count, bool &overflow, hls::stream<Codes> &in,
                 hls::stream<axis_t> &m_out) {
    if (c.sink == SINK_FEATURE) {
        word_t hold = 0, cur = 0;
        bool have = false;
        int fill = 0;
    PACK:
        while (true) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=6400 max=128000
            const Codes y = in.read();
            if (y.end) break;
            uint64_t d = fill == 0 ? 0 : uint64_t(cur);
            for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                d |= uint64_t(int(y.v[o]) & 0xFF) << (8 * (fill * NO + o));
            }
            cur = d;
            if (fill == 8 / NO - 1 || y.last) {      // the word before the newest one leaves: TLAST is known at the end
                if (have) m_out.write(axis(hold, false));
                hold = cur;
                have = true;
                fill = 0;
            } else fill++;
        }
        m_out.write(axis(hold, true));
    } else if (c.sink == SINK_CLASS) {
        int best = 0, arg = 0, n = 0;
        bool over = false;
    MAXIMUM:
        while (true) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=8000 max=128000
            const Codes y = in.read();
            if (y.end) break;
            int b = y.co == 0 ? -1024 : best, a = y.co == 0 ? 0 : arg;
            for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                if (int(y.v[o]) > b) { b = int(y.v[o]); a = int(y.co) * NO + o; }
            }
            best = b;
            arg = a;
            if (y.last && b > int(c.thr)) {
                if (n < MAX_CAND) {
                    Candidate k;
                    k.x = y.x;
                    k.y = y.y;
                    k.cls = a;
                    k.score = b;
                    list[n++] = k;
                } else over = true;
            }
        }
        count = n;
        overflow = over;
        m_out.write(axis(word_t(uint64_t(n) | (uint64_t(over) << 16) | (uint64_t(0xC) << 60)), true));
    } else {
        int n = 0;
    CANDIDATE:
        while (true) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=300
            sN<LOGIT_W> z[4][16];
#pragma HLS ARRAY_PARTITION variable=z complete dim=0
            int top[4] = {-1024, -1024, -1024, -1024};
#pragma HLS ARRAY_PARTITION variable=top complete
            bool end = false;
        READ:
            for (int g = 0; g < 64 / NO; g++) {
#pragma HLS PIPELINE II=1
                const Codes y = in.read();
                if (y.end) { end = true; break; }
                for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                    const int b = g * NO + o;
                    z[b >> 4][b & 15] = y.v[o];
                }
                int m = top[(g * NO) >> 4];
                for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                    if (int(y.v[o]) > m) m = int(y.v[o]);
                }
                top[(g * NO) >> 4] = m;
            }
            if (end) break;
            int dist[4];
#pragma HLS ARRAY_PARTITION variable=dist complete
            uN<21> Ns = 0;
            uN<17> Ds = 0;
        EXPECT:
            for (int g = 0; g < 64 / NO; g++) {
#pragma HLS PIPELINE II=1
                const int s = (g * NO) >> 4, b0 = (g * NO) & 15;
                int en = 0, ed = 0;
                for (int o = 0; o < NO; o++) {
#pragma HLS UNROLL
                    const int d = top[s] - int(z[s][b0 + o]);
                    const int e = d > 255 ? 0 : int(EXP_TABLE[d & 255]);
                    en += (b0 + o) * e;      // a factor 0..15: shifts and adds
                    ed += e;
                }
                const uN<21> Nn = uN<21>((b0 == 0 ? 0 : int(Ns)) + en);
                const uN<17> Dn = uN<17>((b0 == 0 ? 0 : int(Ds)) + ed);
                Ns = Nn;
                Ds = Dn;
                if (b0 + NO == 16) dist[s] = int(quotient(Nn, Dn));
            }
            const Candidate k = list[n];
            const int ax = (2 * int(k.x) + 1) << (FRAC - 1), ay = (2 * int(k.y) + 1) << (FRAC - 1), sc = c.scale;
            const int x1 = (ax - dist[0]) << sc, y1 = (ay - dist[1]) << sc, x2 = (ax + dist[2]) << sc, y2 = (ay + dist[3]) << sc;
            m_out.write(axis(word_t(uint64_t(x1 & 0xFFFF) | uint64_t(y1 & 0xFFFF) << 16 | uint64_t(x2 & 0xFFFF) << 32 |
                                    uint64_t(y2 & 0xFFFF) << 48), false));
            m_out.write(axis(word_t(uint64_t(int(k.score) & 0xFFFF) | uint64_t(k.cls) << 16 | uint64_t(c.scale) << 24 |
                                    uint64_t(k.x) << 32 | uint64_t(k.y) << 40), false));
            n++;
        }
        m_out.write(axis(word_t(uint64_t(n) | (uint64_t(overflow) << 16) | (uint64_t(0xC) << 60)), true));
    }
}

static void run(const Layer c, const i8 wmem[WDEPTH][NO][NI][NK], const sN<32> bias[GDEPTH][NO],
                const uN<16> mul[GDEPTH][NO], const uN<4> shift[GDEPTH][NO], const u8 table[NO][512][4],
                const word_t M[128], const word_t D[128], Candidate list[MAX_CAND], uN<11> &count, bool &overflow,
                hls::stream<axis_t> &s_in, hls::stream<axis_t> &m_out) {
#pragma HLS DATAFLOW
    hls::stream<Group> groups("groups");
    hls::stream<Codes> codes("codes");
#pragma HLS STREAM variable=groups depth=8
#pragma HLS STREAM variable=codes depth=32
    feed(c, wmem, M, D, s_in, groups);
    post(c, bias, mul, shift, table, groups, codes);
    sink(c, list, count, overflow, codes, m_out);
}

// ------------------------------------------------------------------ marks: candidates (M) and their 3x3 neighbours (D)
static void mark(const Layer c, const Candidate list[MAX_CAND], int n, word_t M[128], word_t D[128]) {
CLEAR:
    for (int a = 0; a < 128; a++) {
#pragma HLS PIPELINE II=1
        M[a] = 0;
        D[a] = 0;
    }
SET:
    for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=300
        const int W = c.w, H = c.h, cx = list[i].x, cy = list[i].y, cell = cy * W + cx;
        M[cell >> 6] = word_t(uint64_t(M[cell >> 6]) | (uint64_t(1) << (cell & 63)));
        for (int k = 0; k < 9; k++) {
#pragma HLS PIPELINE II=2
            const int y = cy + k / 3 - 1, x = cx + k % 3 - 1, t = y * W + x;
            if (x >= 0 && x < W && y >= 0 && y < H)
                D[t >> 6] = word_t(uint64_t(D[t >> 6]) | (uint64_t(1) << (t & 63)));
        }
    }
}

void y8_head(hls::stream<axis_t> &s_in, hls::stream<axis_t> &m_out) {
#pragma HLS INTERFACE axis port=s_in
#pragma HLS INTERFACE axis port=m_out
#pragma HLS INTERFACE s_axilite port=return
    static i8 wmem[WDEPTH][NO][NI][NK];
#pragma HLS ARRAY_PARTITION variable=wmem complete dim=2
#pragma HLS ARRAY_PARTITION variable=wmem complete dim=3
#pragma HLS ARRAY_RESHAPE variable=wmem complete dim=4
#pragma HLS BIND_STORAGE variable=wmem type=ram_s2p impl=bram
    static sN<32> bias[GDEPTH][NO];
    static uN<16> mul[GDEPTH][NO];
    static uN<4> shift[GDEPTH][NO];
#pragma HLS ARRAY_PARTITION variable=bias complete dim=2
#pragma HLS ARRAY_PARTITION variable=mul complete dim=2
#pragma HLS ARRAY_PARTITION variable=shift complete dim=2
    static u8 table[NO][512][4];
#pragma HLS ARRAY_PARTITION variable=table complete dim=1
#pragma HLS ARRAY_RESHAPE variable=table complete dim=3
#pragma HLS BIND_STORAGE variable=table type=ram_s2p impl=bram
    static word_t M[128], D[128];
#pragma HLS BIND_STORAGE variable=M type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=D type=ram_2p impl=lutram
    static Candidate list[MAX_CAND];
    static uN<11> count = 0;
    static bool overflow = false;

    const word_t a = s_in.read().data, b = s_in.read().data;
    Layer c;
    c.w = bits<0, 10>(a);    c.h = bits<10, 10>(a);    c.ci = bits<20, 7>(a);  c.co = bits<27, 7>(a);
    c.k1 = bits<34, 1>(a);   c.s2 = bits<35, 1>(a);    c.sink = bits<36, 2>(a); c.gate = bits<38, 2>(a);
    c.compact = bits<40, 1>(a); c.lut = bits<41, 1>(a); c.zx = bits<42, 8>(a); c.scale = bits<50, 2>(a);
    c.thr = sbits<0, 16>(b); c.wn = bits<16, 11>(b);   c.c2 = bits<32, 9>(b);
PARAMS:
    for (int i = 0; i < int(c.c2); i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=64 max=80
        const word_t d = s_in.read().data;
        bias[i / NO][i % NO] = sbits<0, 32>(d);
        mul[i / NO][i % NO] = bits<32, 16>(d);
        shift[i / NO][i % NO] = bits<48, 4>(d);
    }
    if (c.lut) {
    TABLE:
        for (int i = 0; i < 512; i += 2) {
#pragma HLS PIPELINE II=2
            const word_t d = s_in.read().data;
            for (int h = 0; h < 2; h++)
                for (int o = 0; o < NO; o++)
                    for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
                        table[o][i + h][k] = byte_of(d, 4 * h + k);
                    }
        }
    }
WEIGHTS:
    for (int i = 0; i < int(c.wn); i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=640
        i8 row[NO * NI * NK];
#pragma HLS ARRAY_PARTITION variable=row complete
        for (int j = 0; j < NO * NK; j++) {  // registers collect one address; the memory is then written at once
#pragma HLS PIPELINE II=1
            const word_t d = s_in.read().data;
            for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                row[8 * j + k] = i8(int8_t(uint64_t(d) >> (8 * k)));
            }
            if (j == NO * NK - 1)
                for (int o = 0; o < NO; o++)
                    for (int n = 0; n < NI; n++)
                        for (int k = 0; k < NK; k++) {
#pragma HLS UNROLL
                            wmem[i][o][n][k] = row[(o * NI + n) * NK + k];
                        }
        }
    }
    run(c, wmem, bias, mul, shift, table, M, D, list, count, overflow, s_in, m_out);
    if (c.sink == SINK_CLASS) mark(c, list, count, M, D);
}
