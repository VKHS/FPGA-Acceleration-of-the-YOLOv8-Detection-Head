// The arithmetic units one by one, with far more operands than photographs would ever bring. Compiled three times:
//   UNIT_DSP      y8_dsp_pair      every weight pair with every activation, in both slices of the cascade: 33.3 million clocks
//   UNIT_REQUANT  y8_requant       random and extreme operands in the three modes
//   UNIT_BOX      y8_box_decoder   random and extreme logits, whole boxes
// The expected values come from the formulas in the comments of the Verilog, computed with 64-bit integers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

#include "verilated.h"
#if defined(UNIT_DSP)
#include "Vy8_dsp_pair.h"
using Unit = Vy8_dsp_pair;
#elif defined(UNIT_REQUANT)
#include "Vy8_requant.h"
using Unit = Vy8_requant;
#else
#include "Vy8_box_decoder.h"
using Unit = Vy8_box_decoder;
#endif

static Unit *u;
static uint64_t checked = 0, wrong = 0;
static std::mt19937_64 rng(1);
static int64_t pick(int64_t lo, int64_t hi) { return lo + int64_t(rng() % uint64_t(hi - lo + 1)); }
static void edge() { u->clk = 1; u->eval(); u->clk = 0; u->eval(); }
static void check(bool ok, const char *what, long long got, long long want) {
    checked++;
    if (!ok && wrong++ < 5) std::printf("%s: %lld instead of %lld\n", what, got, want);
}

#if defined(UNIT_DSP)
static void sweep(bool second) {
    struct E { int lo, hi; };
    std::deque<E> pipe;
    int late1 = 0, late0 = 0, latex = 0;                    // the b operands enter one clock after the a operands
    const int weights = 255;
    for (int64_t i = 0; i < int64_t(weights) * weights * 256 + 6; i++) {
        const int x = int(i & 255), w0 = int((i >> 8) % weights) - 127, w1 = int((i >> 8) / weights % weights) - 127;
        const int r1 = i & 1 ? int(pick(-127, 127)) : (rng() & 1 ? 127 : -127), r0 = i & 1 ? int(pick(-127, 127)) : (rng() & 1 ? 127 : -127), rx = i & 1 ? int(pick(0, 255)) : 255;
        const int a1 = second ? r1 : w1, a0 = second ? r0 : w0, ax = second ? rx : x, b1 = second ? w1 : r1, b0 = second ? w0 : r0, bx = second ? x : rx;
        u->w1a = uint8_t(a1); u->w0a = uint8_t(a0); u->xa = uint8_t(ax);
        u->w1b = uint8_t(late1); u->w0b = uint8_t(late0); u->xb = uint8_t(latex);
        late1 = b1; late0 = b0; latex = bx;
        pipe.push_back({a0 * ax + b0 * bx, a1 * ax + b1 * bx});
        edge();
        if (pipe.size() == 5) {                             // p follows the a operands by five clocks
            const int64_t p = int64_t(u->p << 16) >> 16;
            const int lo = int(int64_t(uint64_t(p) << 47) >> 47), hi = int(int64_t(uint64_t(p) << 29) >> 46) + (lo < 0);
            check(lo == pipe.front().lo && hi == pipe.front().hi, "dsp pair", lo, pipe.front().lo);
            pipe.pop_front();
        }
    }
}
static void run() { sweep(false); sweep(true); }

#elif defined(UNIT_REQUANT)
static uint8_t table[2048];
static int64_t expected(int64_t sum, int64_t bias, int64_t mul, int s, bool hidden, bool wide) {
    const int64_t v = ((sum + bias) * mul + (int64_t(1) << (15 + s))) >> (16 + s);
    const int64_t top = hidden ? 1023 : wide ? 511 : 127, w = std::min(top, std::max(-top - 1, v));
    return hidden ? table[w + 1024] : w;
}
static void run() {
    for (int i = 0; i < 512; i++) {
        u->twe = 1; u->twa = i; u->twd = 0;
        for (int b = 0; b < 4; b++) { table[4 * i + b] = uint8_t(rng()); u->twd |= uint32_t(table[4 * i + b]) << (8 * b); }
        edge();
    }
    u->twe = 0;
    for (int mode = 0; mode < 3; mode++) {
        u->hidden = mode == 0; u->wide = mode == 1;
        std::deque<int64_t> pipe;
        for (int i = 0; i < 6000000; i++) {
            const int64_t top = (1 << 24) - 1;
            int64_t bias = pick(-(1 << 22), 1 << 22), sum = pick(-(1 << 23), 1 << 23), mul = pick(1 << 15, 65535);
            int s = int(pick(0, 15));
            if (i % 8 == 0) { sum = (rng() & 1 ? top : -top - 1) - std::max<int64_t>(-(1 << 22), std::min<int64_t>(1 << 22, bias)); if (sum > top || sum < -top - 1) sum -= sum > 0 ? 1 << 22 : -(1 << 22); }
            if (i % 8 == 1) mul = rng() & 1 ? 65535 : 32768;
            if (i % 8 == 2) sum = pick(-2, 2) - bias;                                       // around zero: the rounding
            if (i % 8 == 3) { s = int(pick(0, 4)); sum = pick(-200000, 200000) - bias; }    // around the ends of the range
            if (sum > top) sum = top;
            if (sum < -top - 1) sum = -top - 1;
            if (sum + bias > top || sum + bias < -top - 1) bias = 0;
            u->sum = uint32_t(sum) & 0x1FFFFFF; u->bias = uint32_t(bias) & 0x1FFFFFF; u->mul = uint16_t(mul); u->s = uint8_t(s);
            pipe.push_back(expected(sum, bias, mul, s, mode == 0, mode == 1));
            edge();
            if (pipe.size() == 9) {                         // nine clocks from sum to y
                const int y = int(int32_t(uint32_t(u->y) << 22) >> 22), got = mode == 0 ? (u->y & 0xFF) : y;
                check(got == pipe.front(), "requantiser", got, pipe.front());
                pipe.pop_front();
            }
        }
        for (int i = 0; i < 12; i++) edge();
    }
}

#else
static void run() {
    int e[1024];
    for (int d = 0; d < 1024; d++) e[d] = d > 255 ? 0 : int(std::lround(4095 * std::exp(-d / 16.)));
    static uint32_t list[1024];
    for (auto &c : list) c = uint32_t(rng()) & 0x1FFFFFFF;                                  // score, class, row, column
    std::deque<uint64_t> want;
    for (int round = 0; round < 500; round++) {
        u->rst = round == 0; u->clear = 1; u->valid = 0; edge(); edge(); u->rst = 0; u->clear = 0;
        const int scale = round % 3;
        u->scale = scale;
        want.clear();
        for (int i = 0; i < 1024 * 16 + 60; i++) {
            const int box = i / 16, group = i % 16;
            static int z[64];
            u->valid = box < 1024;
            if (box < 1024) {
                if (group == 0) {
                    const int kind = int(rng() % 4), width = kind == 0 ? 511 : kind == 1 ? 40 : 160;    // flat, steep, one hot
                    for (int &v : z) v = kind == 3 ? (rng() % 16 ? -512 : 511) : int(pick(-width, width));
                    int64_t q[4];
                    for (int side = 0; side < 4; side++) {
                        const int *l = z + 16 * side, top = *std::max_element(l, l + 16);
                        int64_t N = 0, D = 0;
                        for (int j = 0; j < 16; j++) { const int w = e[top - l[j]]; N += int64_t(j) * w; D += w; }
                        q[side] = ((N << 7) + D) / (2 * D);
                    }
                    const uint32_t c = list[box];
                    const int64_t cx = c & 127, cy = c >> 7 & 127, ax = (2 * cx + 1) * 32, ay = (2 * cy + 1) * 32;
                    const auto w16 = [&](int64_t v, int at) { return uint64_t(uint16_t(v * (1 << scale))) << at; };
                    want.push_back(w16(ax - q[0], 0) | w16(ay - q[1], 16) | w16(ax + q[2], 32) | w16(ay + q[3], 48));
                    want.push_back(uint64_t(uint16_t(int8_t(c >> 21))) | uint64_t(c >> 14 & 127) << 16 | uint64_t(scale) << 24 | uint64_t(cx) << 32 | uint64_t(cy) << 40);
                }
                u->co = group;
                u->v0 = z[4 * group] & 1023; u->v1 = z[4 * group + 1] & 1023; u->v2 = z[4 * group + 2] & 1023; u->v3 = z[4 * group + 3] & 1023;
            }
            const uint32_t answer = list[u->ra];                                            // the list memory has a register
            edge();
            u->rd = answer;
            u->eval();
            if (u->ovalid) {
                if (want.empty()) { check(false, "box decoder: a word too many", 0, 0); continue; }
                check(u->odata == want.front(), "box decoder", (long long)u->odata, (long long)want.front());
                want.pop_front();
            }
        }
        check(want.empty() && u->count == 1024, "box decoder: count", u->count, 1024);
    }
}
#endif

int main() {
    u = new Unit;
    u->clk = 0;
    u->eval();                                              // without it, the first rising edge would not be one
    run();
    std::printf("%llu checked, %llu wrong\n", (unsigned long long)checked, (unsigned long long)wrong);
    return wrong != 0;
}
double sc_time_stamp() { return 0; }
