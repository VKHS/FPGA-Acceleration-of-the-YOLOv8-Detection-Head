#include "engine.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "kernels.h"

namespace y8 {

namespace {
double ms_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint8_t *align64(uint8_t *p) { return p + (-reinterpret_cast<uintptr_t>(p) & 63); }
}  // namespace

Engine::Engine(const std::string &path, int threads) : part_ms(3), threads_(threads) {
    std::ifstream f(path, std::ios::binary);
    uint32_t h[8];
    if (!f.read(reinterpret_cast<char *>(h), 32) || std::memcmp(h, "Y8PS", 4) || h[1] != 1) throw std::runtime_error("not a model file: " + path);
    integer_ = h[2];
    size_ = int(h[3]);
    ops_.resize(h[4]);
    f.read(reinterpret_cast<char *>(ops_.data()), std::streamsize(160) * h[4]);
    f.seekg((32 + 160 * long(h[4]) + 63) / 64 * 64);
    arena_.resize(h[5] + 64);
    data_.resize(h[6] + 64);
    mem_ = align64(arena_.data());
    dat_ = align64(data_.data());
    if (!f.read(reinterpret_cast<char *>(dat_), h[6])) throw std::runtime_error("truncated model file: " + path);
    int b = 0, c = 3;
    for (const Op &o : ops_)
        if (o.type == 0 && !o.act) out_[o.y.c == 64 ? b++ : c++] = o.y;
    for (int s = 0; s < 3; s++)
        for (const Op &o : ops_)
            if (o.part == 2 && o.a.n == size_ >> (3 + s)) { in_[s] = o.a; break; }
}

// One convolution, output rows [r0, r1). Rows of a 3x3 layer are copied once into padded lines, so every window is three
// contiguous runs whatever the pitch of the input buffer, and the border needs no special case.
void Engine::conv_i8(const Op &o, int r0, int r1) {
    const int k = o.k, p = k / 2, c1 = o.a.c, c2 = o.y.c, W = o.a.n, Wo = o.y.n, line = (W + 2 * p) * c1 + 64;
    const int len = (k * c1 + 15) / 16 * 16, block = k * len * 4;
    const int8_t *src = reinterpret_cast<int8_t *>(mem_ + o.a.off), *w = reinterpret_cast<int8_t *>(dat_ + o.w), *lut = reinterpret_cast<int8_t *>(dat_ + o.lut);
    const int32_t *bias = reinterpret_cast<int32_t *>(dat_ + o.bias), *mul = reinterpret_cast<int32_t *>(dat_ + o.mul), *sh = reinterpret_cast<int32_t *>(dat_ + o.shift);
    const int lo = o.act ? -1024 : -(1 << (o.bits - 1)), hi = o.act ? 1023 : (1 << (o.bits - 1)) - 1;
    std::vector<int8_t> lines(size_t(line) * 3, int8_t(o.zx));
    int have[3] = {-9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const int8_t *row[3];
        for (int q = 0; q < k; q++) {
            const int y = r * o.s - p + q;
            if (k == 1) { row[0] = src + size_t(y) * W * o.a.pitch; break; }
            const int slot = (y + 3) % 3;
            int8_t *l = &lines[size_t(line) * slot];
            if (have[slot] != y) {
                have[slot] = y;
                if (y < 0 || y >= W) std::memset(l, o.zx, line);
                else {
                    const int8_t *s = src + size_t(y) * W * o.a.pitch;
                    std::memset(l, o.zx, c1);
                    if (o.a.pitch == c1) std::memcpy(l + c1, s, size_t(W) * c1);
                    else for (int x = 0; x < W; x++) std::memcpy(l + (x + 1) * c1, s + size_t(x) * o.a.pitch, c1);
                    std::memset(l + (W + 1) * c1, o.zx, c1);
                }
            }
            row[q] = l;
        }
        const int step = (k == 1 ? o.a.pitch : c1) * o.s;
        for (int g = 0; g < c2; g += 4) {
            const int m = std::min(4, c2 - g);
            const int8_t *wg = w + size_t(g / 4) * block;
            for (int x = 0; x < Wo; x += 2) {
                const int x1 = std::min(x + 1, Wo - 1);
                const int8_t *a0[3], *a1[3];
                for (int q = 0; q < k; q++) { a0[q] = row[q] + x * step; a1[q] = row[q] + x1 * step; }
                int32_t s[2][4], v[4];
                kernel_i8(a0, a1, wg, k, len, s[0], s[1]);
                for (int t = 0; t < 2; t++) {
                    const size_t at = (size_t(r) * Wo + (t ? x1 : x)) * o.y.pitch + g;
                    requant(s[t], bias + g, mul + g, sh + g, lo, hi, v);
                    if (o.act) { int8_t *y = reinterpret_cast<int8_t *>(mem_ + o.y.off) + at; for (int j = 0; j < m; j++) y[j] = lut[v[j] + 1024]; }
                    else { int16_t *y = reinterpret_cast<int16_t *>(mem_ + o.y.off) + at; for (int j = 0; j < m; j++) y[j] = int16_t(v[j]); }
                }
            }
        }
    }
}

void Engine::conv_f32(const Op &o, int r0, int r1) {
    const int k = o.k, p = k / 2, c1 = o.a.c, c2 = o.y.c, W = o.a.n, Wo = o.y.n, line = (W + 2 * p) * c1 + 16;
    const int len = k * c1, block = k * len * 8;
    const float *src = reinterpret_cast<float *>(mem_ + o.a.off), *w = reinterpret_cast<float *>(dat_ + o.w), *bias = reinterpret_cast<float *>(dat_ + o.bias);
    float *dst = reinterpret_cast<float *>(mem_ + o.y.off);
    std::vector<float> lines(size_t(line) * 3, 0.f);
    int have[3] = {-9, -9, -9};
    for (int r = r0; r < r1; r++) {
        const float *row[3];
        for (int q = 0; q < k; q++) {
            const int y = r * o.s - p + q;
            if (k == 1) { row[0] = src + size_t(y) * W * o.a.pitch; break; }
            const int slot = (y + 3) % 3;
            float *l = &lines[size_t(line) * slot];
            if (have[slot] != y) {
                have[slot] = y;
                if (y < 0 || y >= W) std::fill(l, l + line, 0.f);
                else for (int x = 0; x < W; x++) std::memcpy(l + (x + 1) * c1, src + (size_t(y) * W + x) * o.a.pitch, sizeof(float) * c1);
                if (y >= 0 && y < W) { std::fill(l, l + c1, 0.f); std::fill(l + (W + 1) * c1, l + (W + 2) * c1, 0.f); }
            }
            row[q] = l;
        }
        const int step = (k == 1 ? o.a.pitch : c1) * o.s;
        for (int g = 0; g < c2; g += 8) {
            const int m = std::min(8, c2 - g);
            for (int x = 0; x < Wo; x += 4) {
                const float *a[4][3];
                for (int t = 0; t < 4; t++)
                    for (int q = 0; q < k; q++) a[t][q] = row[q] + std::min(x + t, Wo - 1) * step;
                float s[4][8];
                kernel_f32(a, w + size_t(g / 8) * block, k, len, bias + g, s);
                for (int t = 0; t < 4 && x + t < Wo; t++) {
                    if (o.act) silu8(s[t]);
                    std::memcpy(dst + (size_t(r) * Wo + x + t) * o.y.pitch + g, s[t], sizeof(float) * m);
                }
            }
        }
    }
}

template <class T>
static void pool5(const uint8_t *mem, const Op &o, T low) {
    const int n = o.a.n, c = o.a.c;
    const T *src = reinterpret_cast<const T *>(mem + o.a.off);
    T *dst = reinterpret_cast<T *>(const_cast<uint8_t *>(mem) + o.y.off);
    std::vector<T> h(size_t(n) * n * c, low);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++)
            for (int d = std::max(0, x - 2); d <= std::min(n - 1, x + 2); d++) {
                T *q = &h[(size_t(y) * n + x) * c];
                const T *s = src + (size_t(y) * n + d) * o.a.pitch;
                for (int i = 0; i < c; i++) q[i] = q[i] > s[i] ? q[i] : s[i];
            }
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            T *q = dst + (size_t(y) * n + x) * o.y.pitch;
            for (int i = 0; i < c; i++) q[i] = low;
            for (int d = std::max(0, y - 2); d <= std::min(n - 1, y + 2); d++) {
                const T *s = &h[(size_t(d) * n + x) * c];
                for (int i = 0; i < c; i++) q[i] = q[i] > s[i] ? q[i] : s[i];
            }
        }
}

void Engine::exec(const Op &o) {
    if (o.type == 0) {
        auto job = [&](int r0, int r1) { integer_ ? conv_i8(o, r0, r1) : conv_f32(o, r0, r1); };
        if (threads_ == 1) return job(0, o.y.n);
        std::vector<std::thread> t;
        for (int i = 1; i < threads_; i++) t.emplace_back(job, o.y.n * i / threads_, o.y.n * (i + 1) / threads_);
        job(0, o.y.n / threads_);
        for (auto &x : t) x.join();
    } else if (o.type == 1) {
        const size_t px = size_t(o.y.n) * o.y.n;
        for (size_t i = 0; i < px; i++) {
            if (integer_) {
                const int8_t *a = reinterpret_cast<int8_t *>(mem_ + o.a.off) + i * o.a.pitch, *b = reinterpret_cast<int8_t *>(mem_ + o.b.off) + i * o.b.pitch;
                int8_t *y = reinterpret_cast<int8_t *>(mem_ + o.y.off) + i * o.y.pitch;
                for (int c = 0; c < o.y.c; c++) y[c] = int8_t(std::min(127, std::max(-128, a[c] + b[c] - o.zx)));
            } else {
                const float *a = reinterpret_cast<float *>(mem_ + o.a.off) + i * o.a.pitch, *b = reinterpret_cast<float *>(mem_ + o.b.off) + i * o.b.pitch;
                float *y = reinterpret_cast<float *>(mem_ + o.y.off) + i * o.y.pitch;
                for (int c = 0; c < o.y.c; c++) y[c] = a[c] + b[c];
            }
        }
    } else if (o.type == 2) {
        integer_ ? pool5<int8_t>(mem_, o, -128) : pool5<float>(mem_, o, -1e30f);
    } else {
        const int n = o.y.n, e = integer_ ? 1 : 4;
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                std::memcpy(mem_ + o.y.off + (size_t(y) * n + x) * o.y.pitch * e, mem_ + o.a.off + (size_t(y / 2) * (n / 2) + x / 2) * o.a.pitch * e, size_t(o.y.c) * e);
    }
}

void Engine::run(const uint8_t *rgb, int last_part) {
    const size_t n = size_t(size_) * size_ * 3;
    uint8_t *in = mem_ + ops_[0].a.off;
    if (integer_) for (size_t i = 0; i < n; i++) in[i] = rgb[i] ^ 0x80;                       // q - 128
    else for (size_t i = 0; i < n; i++) reinterpret_cast<float *>(in)[i] = rgb[i] * (1.f / 255.f);
    std::fill(part_ms.begin(), part_ms.end(), 0.);
    for (const Op &o : ops_) {
        if (o.part > last_part) continue;
        const double t = ms_now();
        exec(o);
        part_ms[o.part] += ms_now() - t;
    }
}

void Engine::feature(int s, uint8_t *out) const {
    const size_t cells = size_t(in_[s].n) * in_[s].n, pitch = in_[s].pitch, channels = in_[s].c;
    const uint8_t *from = mem_ + in_[s].off;
    for (size_t i = 0; i < cells; i++) {
        const uint8_t *__restrict p = from + i * pitch;
        uint8_t *__restrict q = out + i * channels;
        for (size_t c = 0; c < channels; c++) q[c] = p[c] ^ 0x80;      // the engine stores q - 128
    }
}

const int16_t *Engine::logits16(int i) const { return reinterpret_cast<int16_t *>(mem_ + out_[i].off); }
const float *Engine::logitsf(int i) const { return reinterpret_cast<float *>(mem_ + out_[i].off); }

// ---------------------------------------------------------------- post-processing
namespace {
float overlap(const float *a, const float *b) {
    const float w = std::min(a[2], b[2]) - std::max(a[0], b[0]), h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const float i = w * h;
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
}
}  // namespace

std::vector<Detection> nms(const std::vector<Detection> &c, float iou, int max_det) {
    std::vector<int> o(c.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return c[a].score > c[b].score; });
    std::vector<Detection> out;
    for (int i : o) {
        bool ok = true;
        for (const Detection &k : out)
            if (k.cls == c[i].cls && overlap(&k.x1, &c[i].x1) > iou) { ok = false; break; }
        if (!ok) continue;
        out.push_back(c[i]);
        if (int(out.size()) == max_det) break;
    }
    return out;
}

std::vector<Detection> detect_records(const uint64_t *w, int n, float iou, int max_det) {
    std::vector<Detection> c(static_cast<size_t>(n));
    for (int i = 0; i < n; i++, w += 2) {
        const auto at = [&](int k) { return float(int16_t(w[0] >> (16 * k))) * 0.125f; };
        c[i] = {at(0), at(1), at(2), at(3), 1.f / (1.f + std::exp(-float(int16_t(w[1])) * 0.0625f)), int(w[1] >> 16 & 0xFF)};
    }
    return nms(c, iou, max_det);
}

std::vector<Detection> Engine::detect(float conf, float iou, int max_det, bool naive, int *candidates) const {
    std::vector<Detection> c;
    // the accelerator's decoder: table of exp(-d/16) * 4095, distances with six fraction bits
    static std::vector<int32_t> table;
    if (table.empty())
        for (int d = 0; d < 1024; d++) table.push_back(int32_t(std::lround(4095 * std::exp(-d / 16.))));
    const float t = std::log(conf / (1 - conf));
    const int ti = int(std::floor(t * 16));
    for (int s = 0; s < 3; s++) {
        const int n = out_[s].n, stride = size_ / n;
        std::vector<float> prob, dist;
        if (naive) {                               // everything in floating point, then the threshold
            const size_t m = size_t(n) * n;
            prob.resize(m * 80);
            dist.resize(m * 4);
            for (size_t i = 0; i < m * 80; i++) prob[i] = 1.f / (1.f + std::exp(-(integer_ ? logits16(3 + s)[i] * 0.0625f : logitsf(3 + s)[i])));
            for (size_t i = 0; i < m * 4; i++) {
                float e[16], sum = 0, x = 0;
                for (int j = 0; j < 16; j++) sum += e[j] = std::exp(integer_ ? logits16(s)[i * 16 + j] * 0.0625f : logitsf(s)[i * 16 + j]);
                for (int j = 0; j < 16; j++) x += j * (e[j] / sum);
                dist[i] = x;
            }
        }
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const size_t i = size_t(y) * n + x;
                float d[4], score;
                int k = 0;
                if (naive) {
                    const float *q = &prob[i * 80];
                    k = int(std::max_element(q, q + 80) - q);
                    if (!(q[k] > conf)) continue;
                    score = q[k];
                    std::copy(&dist[i * 4], &dist[i * 4 + 4], d);
                } else if (integer_) {             // threshold on the logit; only survivors are decoded
                    const int16_t *q = logits16(3 + s) + i * 80;
                    const int m = max_i16(q, 80);
                    if (m <= ti) continue;
                    while (q[k] != m) k++;
                    score = 1.f / (1.f + std::exp(-m * 0.0625f));
                    for (int side = 0; side < 4; side++) {
                        const int16_t *z = logits16(s) + i * 64 + side * 16;
                        const int top = max_i16(z, 16);
                        int64_t N = 0, D = 0;
                        for (int j = 0; j < 16; j++) { const int e = table[top - z[j]]; N += j * e; D += e; }
                        d[side] = float(((N << 7) + D) / (2 * D)) * (1.f / 64);
                    }
                } else {
                    const float *q = logitsf(3 + s) + i * 80;
                    k = int(std::max_element(q, q + 80) - q);
                    if (!(q[k] > t)) continue;
                    score = 1.f / (1.f + std::exp(-q[k]));
                    for (int side = 0; side < 4; side++) {
                        const float *z = logitsf(s) + i * 64 + side * 16;
                        const float top = *std::max_element(z, z + 16);
                        float N = 0, D = 0;
                        for (int j = 0; j < 16; j++) { const float e = std::exp(z[j] - top); N += j * e; D += e; }
                        d[side] = N / D;
                    }
                }
                c.push_back({(x + .5f - d[0]) * stride, (y + .5f - d[1]) * stride, (x + .5f + d[2]) * stride, (y + .5f + d[3]) * stride, score, k});
            }
    }
    if (candidates) *candidates = int(c.size());
    return nms(c, iou, max_det);
}

}  // namespace y8
