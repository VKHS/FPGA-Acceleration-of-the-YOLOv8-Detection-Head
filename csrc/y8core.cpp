// y8core: the bit-accurate reference of the integer head, box decoding, NMS and the AP matcher.
//
// Plain C++ with a C interface, called from y8head/core.py through ctypes. The integer functions define
// the arithmetic that hls/ and rtl/ reproduce word for word:
//
//   acc[o]  = bias[o] + sum_{r,c,i} w[o][r][c][i] * x[y+r-p][x+c-p][i]          (outside the map: x = zx)
//   t[o]    = (acc[o] * mul[o] + 2^(shift[o]-1)) >> shift[o]                     (arithmetic shift)
//   hidden  : y[o] = lut[ sat(t[o], lut_bits) + 2^(lut_bits-1) ]
//   output  : y[o] = sat(t[o], out_bits)
//
// Feature maps are NHWC, weights are OHWI.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

// Four filters on two windows of 64 m values. Every weight is loaded once, and eight sums advance together, so that the
// multipliers stay busy (the same idea as the NEON kernel in ps/kernels.h, written for the compiler's vectoriser).
template <class TX, class TW>
inline void dot(const TX *__restrict x, const TX *__restrict z, const TW *__restrict f, int m, int32_t *__restrict a, int32_t *__restrict b) {
    const TW *__restrict f0 = f, *__restrict f1 = f + 64 * m, *__restrict f2 = f + 128 * m, *__restrict f3 = f + 192 * m;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (int j = 0; j < 64 * m; j++) {
        a0 += int32_t(x[j]) * f0[j]; b0 += int32_t(z[j]) * f0[j];
        a1 += int32_t(x[j]) * f1[j]; b1 += int32_t(z[j]) * f1[j];
        a2 += int32_t(x[j]) * f2[j]; b2 += int32_t(z[j]) * f2[j];
        a3 += int32_t(x[j]) * f3[j]; b3 += int32_t(z[j]) * f3[j];
    }
    a[0] += a0; a[1] += a1; a[2] += a2; a[3] += a3;
    b[0] += b0; b[1] += b1; b[2] += b2; b[3] += b3;
}

// Multiplier, rounding shift, saturation.
inline void requantise(int n, const int32_t *__restrict acc, const int32_t *__restrict mul, const int64_t *__restrict half,
                       const int64_t *__restrict shift, int64_t lo, int64_t hi, int32_t *__restrict t) {
    for (int q = 0; q < n; q++) {
        const int64_t v = (int64_t(acc[q]) * mul[q] + half[q]) >> shift[q];
        t[q] = int32_t(v < lo ? lo : v > hi ? hi : v);
    }
}

template <class TY>
inline void look_up(int n, const int32_t *__restrict t, const TY *__restrict zero, TY *__restrict y) {
    for (int q = 0; q < n; q++) y[q] = zero[t[q]];
}

// Zeros on a 64-byte boundary.
template <class T>
struct Aligned {
    std::vector<T> store;
    T *p;
    explicit Aligned(size_t n) : store(n + 64 / sizeof(T), T(0)), p(reinterpret_cast<T *>((reinterpret_cast<uintptr_t>(store.data()) + 63) / 64 * 64)) {}
};

template <class TX, class TW, class TY>
void conv_layer(int H, int W, int c1, int c2, int k, int stride, const TX *x, int zx, const TW *w,
                const int32_t *bias, const int32_t *mul, const int32_t *shift, const TY *lut, int lut_bits,
                int out_bits, TY *y, int32_t *acc_min, int32_t *acc_max) {
    const int p = k / 2, Wp = W + 2 * p, run = k * c1, n = k * run, m = (n + 63) / 64, o4 = (c2 + 3) / 4 * 4;
    const int Ho = (H + stride - 1) / stride, Wo = (W + stride - 1) / stride;
    const int bits = lut ? lut_bits : out_bits;
    const int64_t hi = (int64_t(1) << (bits - 1)) - 1, lo = -hi - 1;
    std::vector<TX> pad(size_t(H + 2 * p) * Wp * c1, TX(zx));
    for (int r = 0; r < H; r++)
        std::memcpy(&pad[(size_t(r + p) * Wp + p) * c1], x + size_t(r) * W * c1, sizeof(TX) * W * c1);
    Aligned<TW> filters(size_t(o4) * m * 64);                            // every filter filled up with zeros to 64 m values
    for (int o = 0; o < c2; o++) std::memcpy(filters.p + size_t(o) * m * 64, w + size_t(o) * n, sizeof(TW) * n);
    std::vector<int64_t> half(c2), sh(c2);
    for (int q = 0; q < c2; q++) { sh[q] = shift[q]; half[q] = int64_t(1) << (shift[q] - 1); }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < Ho; r++) {
        Aligned<TX> window(size_t(m) * 128);
        std::vector<int32_t> acc(size_t(o4) * 2), t(c2), least(c2, INT32_MAX), most(c2, INT32_MIN);
        for (int c = 0; c < Wo; c += 2) {
            for (int e = 0; e < 2; e++) {                                // two pixels; the last one of an odd row twice
                const int at = std::min(c + e, Wo - 1);
                for (int q = 0; q < k; q++)
                    std::memcpy(window.p + size_t(e) * m * 64 + size_t(q) * run, &pad[(size_t(r * stride + q) * Wp + at * stride) * c1], sizeof(TX) * run);
                std::memcpy(&acc[size_t(e) * o4], bias, sizeof(int32_t) * c2);
            }
            for (int o = 0; o < o4; o += 4) dot(window.p, window.p + size_t(m) * 64, filters.p + size_t(o) * m * 64, m, &acc[o], &acc[o4 + o]);
            for (int e = 0; e < 2 && c + e < Wo; e++) {
                const int32_t *s = &acc[size_t(e) * o4];
                requantise(c2, s, mul, half.data(), sh.data(), lo, hi, t.data());
                TY *out = y + (size_t(r) * Wo + c + e) * c2;
                if (lut) look_up(c2, t.data(), lut - lo, out);
                else for (int q = 0; q < c2; q++) out[q] = TY(t[q]);
                if (acc_min)
                    for (int q = 0; q < c2; q++) {
                        least[q] = std::min(least[q], s[q]);
                        most[q] = std::max(most[q], s[q]);
                    }
            }
        }
        if (acc_min) {
#pragma omp critical
            for (int q = 0; q < c2; q++) {
                acc_min[q] = std::min(acc_min[q], least[q]);
                acc_max[q] = std::max(acc_max[q], most[q]);
            }
        }
    }
}

struct Det { float s; int i; };

inline float iou(const float *a, const float *b) {
    const float w = std::min(a[2], b[2]) - std::max(a[0], b[0]), h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0.f;
    const float i = w * h;
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
}

}  // namespace

extern "C" {

void y8_conv_u8(int H, int W, int c1, int c2, int k, int s, const uint8_t *x, int zx, const int8_t *w,
                const int32_t *bias, const int32_t *mul, const int32_t *shift, const uint8_t *lut, int lut_bits,
                uint8_t *y, int32_t *amin, int32_t *amax) {
    conv_layer(H, W, c1, c2, k, s, x, zx, w, bias, mul, shift, lut, lut_bits, 8, y, amin, amax);
}
// Output layer of an 8-bit path: signed logits of out_bits bits, stored in 16-bit words.
void y8_conv_u8_out(int H, int W, int c1, int c2, int k, const uint8_t *x, int zx, const int8_t *w,
                    const int32_t *bias, const int32_t *mul, const int32_t *shift, int out_bits, int16_t *y,
                    int32_t *amin, int32_t *amax) {
    conv_layer<uint8_t, int8_t, int16_t>(H, W, c1, c2, k, 1, x, zx, w, bias, mul, shift, nullptr, 0, out_bits, y,
                                         amin, amax);
}
// Wide path (9 to 16-bit activations). Activations are stored with an offset of -2^(A-1).
void y8_conv_i16(int H, int W, int c1, int c2, int k, const int16_t *x, int zx, const int16_t *w,
                 const int32_t *bias, const int32_t *mul, const int32_t *shift, const int16_t *lut, int lut_bits,
                 int out_bits, int16_t *y, int32_t *amin, int32_t *amax) {
    conv_layer(H, W, c1, c2, k, 1, x, zx, w, bias, mul, shift, lut, lut_bits, out_bits, y, amin, amax);
}

// Expected value of the 16-bin distribution of one box side, integer datapath.
//   d_i = max(z) - z_i,  e_i = elut[d_i],  dist = round(2^F * sum(i*e_i) / sum(e_i))
// z: [n][4][16] logits; dist: [n][4] in units of 2^-F grid cells.
void y8_dfl_int(int n, const int16_t *z, const int32_t *elut, int elut_size, int F, int32_t *dist) {
#pragma omp parallel for schedule(static)
    for (int a = 0; a < n; a++)
        for (int s = 0; s < 4; s++) {
            const int16_t *q = z + size_t(a) * 64 + s * 16;
            int m = q[0];
            for (int i = 1; i < 16; i++) m = std::max<int>(m, q[i]);
            int64_t N = 0, D = 0;
            for (int i = 0; i < 16; i++) {
                const int d = std::min(m - q[i], elut_size - 1);
                N += int64_t(i) * elut[d];
                D += elut[d];
            }
            dist[a * 4 + s] = int32_t(((N << (F + 1)) + D) / (2 * D));
        }
}
void y8_dfl_float(int n, const float *z, float *dist) {
#pragma omp parallel for schedule(static)
    for (int a = 0; a < n; a++)
        for (int s = 0; s < 4; s++) {
            const float *q = z + size_t(a) * 64 + s * 16;
            float m = q[0];
            for (int i = 1; i < 16; i++) m = std::max(m, q[i]);
            float N = 0, D = 0;
            for (int i = 0; i < 16; i++) {
                const float e = std::exp(q[i] - m);
                N += i * e;
                D += e;
            }
            dist[a * 4 + s] = N / D;
        }
}

// Candidates above a logit threshold. multi = 1: every class of a cell that passes (the evaluation protocol of the
// reference); multi = 0: only the best class of a cell (what the hardware filter sends).
int y8_candidates(int n, int nc, const float *logit, float thr, int multi, int cap, int32_t *cell, int32_t *cls,
                  float *score) {
    int m = 0;
    for (int a = 0; a < n; a++) {
        const float *q = logit + size_t(a) * nc;
        if (multi) {
            for (int c = 0; c < nc; c++)
                if (q[c] > thr && m < cap) { cell[m] = a; cls[m] = c; score[m++] = q[c]; }
        } else {
            int b = 0;
            for (int c = 1; c < nc; c++)
                if (q[c] > q[b]) b = c;
            if (q[b] > thr && m < cap) { cell[m] = a; cls[m] = b; score[m++] = q[b]; }
        }
    }
    return m;
}

// Greedy per-class non-maximum suppression; returns the number kept (at most max_det), indices in keep[].
// pairs counts the box pairs whose overlap was evaluated.
int y8_nms(int m, const float *box, const float *score, const int32_t *cls, float thr, int max_det, int max_in,
           int32_t *keep, int64_t *pairs) {
    std::vector<int> o(m);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[a] > score[b]; });
    if (int(o.size()) > max_in) o.resize(max_in);
    std::vector<std::vector<int>> kept(256);
    int n = 0;
    int64_t np = 0;
    for (int i : o) {
        auto &v = kept[cls[i]];
        bool ok = true;
        for (int j : v) {
            np++;
            if (iou(box + 4 * i, box + 4 * j) > thr) { ok = false; break; }
        }
        if (!ok) continue;
        v.push_back(i);
        keep[n++] = i;
        if (n == max_det) break;
    }
    if (pairs) *pairs = np;
    return n;
}

// COCO matching. Detections must be sorted by (group, descending score), ground truth by group, where a group is one
// (class, image) pair. For every IoU threshold t and area range a, flag[t*A*nd + a*nd + d] = 1 (true positive),
// 0 (false positive) or 2 (ignored). The number of ground truths that count is returned in npos[class*A + a].
void y8_match(int ng, const int64_t *det_ptr, const int64_t *gt_ptr, const int32_t *group_cls, const float *db,
              const float *gb, const double *garea, const uint8_t *gcrowd, const uint8_t *gignore, int nT,
              const double *thr, int nA, const double *arng, int max_det, uint8_t *flag, int64_t nd, int64_t *npos) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int g = 0; g < ng; g++) {
        const int64_t d0 = det_ptr[g], g0 = gt_ptr[g];
        const int D = int(std::min<int64_t>(det_ptr[g + 1] - d0, max_det)), G = int(gt_ptr[g + 1] - g0);
        std::vector<double> ov(size_t(D) * G);
        for (int d = 0; d < D; d++)
            for (int j = 0; j < G; j++) {
                const float *a = db + 4 * (d0 + d), *b = gb + 4 * (g0 + j);
                const double w = std::min<double>(a[2], b[2]) - std::max<double>(a[0], b[0]);
                const double h = std::min<double>(a[3], b[3]) - std::max<double>(a[1], b[1]);
                const double i = w > 0 && h > 0 ? w * h : 0;
                const double da = double(a[2] - a[0]) * (a[3] - a[1]), ga = double(b[2] - b[0]) * (b[3] - b[1]);
                ov[size_t(d) * G + j] = i / (gcrowd[g0 + j] ? da : da + ga - i);
            }
        for (int ar = 0; ar < nA; ar++) {
            std::vector<uint8_t> ig(G);
            std::vector<int> order(G);
            int cnt = 0;
            for (int j = 0; j < G; j++) {
                ig[j] = gcrowd[g0 + j] || gignore[g0 + j] || garea[g0 + j] < arng[2 * ar] || garea[g0 + j] > arng[2 * ar + 1];
                cnt += !ig[j];
            }
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ig[a] < ig[b]; });
#pragma omp atomic
            npos[size_t(group_cls[g]) * nA + ar] += cnt;
            for (int t = 0; t < nT; t++) {
                std::vector<uint8_t> used(G, 0);
                for (int d = 0; d < D; d++) {
                    double best = std::min(thr[t], 1 - 1e-10);
                    int m = -1;
                    for (int oj = 0; oj < G; oj++) {
                        const int j = order[oj];
                        if (used[j] && !gcrowd[g0 + j]) continue;
                        if (m > -1 && !ig[m] && ig[j]) break;
                        if (ov[size_t(d) * G + j] < best) continue;
                        best = ov[size_t(d) * G + j];
                        m = j;
                    }
                    const float *a = db + 4 * (d0 + d);
                    const double da = double(a[2] - a[0]) * (a[3] - a[1]);
                    uint8_t f;
                    if (m >= 0) { used[m] = 1; f = ig[m] ? 2 : 1; }
                    else f = (da < arng[2 * ar] || da > arng[2 * ar + 1]) ? 2 : 0;
                    flag[(size_t(t) * nA + ar) * nd + d0 + d] = f;
                }
            }
            for (int t = 0; t < nT; t++)  // detections beyond max_det do not count
                for (int64_t d = d0 + D; d < det_ptr[g + 1]; d++) flag[(size_t(t) * nA + ar) * nd + d] = 2;
        }
    }
}

// Clocks that the accelerator spends in the RUN state of one layer, with a memory that always delivers: the loader and the
// controller of rtl/y8_head_core.v, register by register, without the arithmetic. gate and present are one byte per pixel
// (null: every pixel). idle returns the clocks in which the MAC array did nothing.
int64_t y8_run_clocks(int W, int H, int CI, int CO, int k1, int s2, const uint8_t *gate, const uint8_t *present, int64_t *idle) {
    const int N = W * H, S = k1 ? (CI + 8) / 9 : CI;
    int64_t t = 0, work = 0;
    int q = 0, lj = 0, p = 0, px = 0, py = 0, left = S * CO;
    int64_t room = k1 ? 15 : 3 * W - 1, slack = k1 ? -1 : -W - 2, gain = 0;   // gain: released in the previous clock
    while (p < N || q < N) {
        const bool q_run = q < N && (room >= 0 || p >= N), absent = present && q < N && !present[q];
        const bool q_adv = q_run && (absent || lj == CI - 1);
        const bool active = p < N && (!gate || gate[p]) && !(s2 && ((px | py) & 1));
        const bool issue = active && (slack >= 0 || q >= N);
        const bool p_adv = p < N && (!active || (issue && left == 1));
        // both sides idle or far from any event: jump
        int64_t jump = 1;
        if (issue && !p_adv && (!q_run || (!absent && lj < CI - 1))) {
            jump = left - 1;
            if (q_run && CI - 1 - lj < jump) jump = CI - 1 - lj;
        }
        if (gain) jump = 1;
        room += gain;
        gain = 0;
        t += jump;
        if (issue) { work += jump; left -= int(jump); }
        if (q_run && !absent) lj += int(jump);
        if (q_adv) { q++; lj = 0; room--; slack++; }
        if (p_adv) {
            left = S * CO;
            p++;
            slack--;
            if (k1) gain = 1;
            if (++px == W) { px = 0; py++; if (!k1) gain = W; }
        }
    }
    if (idle) *idle = t + 1 - work;
    return t + 1;
}

}  // extern "C"
