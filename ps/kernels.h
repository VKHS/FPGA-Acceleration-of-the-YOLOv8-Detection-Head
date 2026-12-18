// Inner kernels of the two engines. With NEON they follow the Cortex-A9: 16 quad registers, 8x8->16-bit multiplies that
// pair up with a pairwise accumulate, no fused multiply-add, no dot-product instruction. The portable versions compute
// the same values and serve for tests on other machines.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace y8 {

// ---------------------------------------------------------------- int8: 2 pixels x 4 outputs
// sum[p][o] = sum over runs r and inputs n of w[r][n/16][o][n%16] * a[p][r][n]
#if defined(__ARM_NEON) && defined(__arm__)
// Hand-scheduled for the Cortex-A9. One pass takes 16 inputs of two pixels against four filters: 128 products.
// A widening multiply and a multiply-accumulate on the other half of the registers fill one 16-bit accumulator
// (2 * 127 * 128 < 2^15), a pairwise accumulate folds it into 32 bits. The fold of a filter waits until the products of
// the next one are under way, across the loop end too, so no result is needed before its six clocks have passed.
__attribute__((noinline)) static void kernel_i8(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    const int8_t *x, *y;
    int n;
    __asm__ volatile(
        "vmov.i32 q8, #0\n vmov.i32 q9, #0\n vmov.i32 q10, #0\n vmov.i32 q11, #0\n"
        "vmov.i32 q12, #0\n vmov.i32 q13, #0\n vmov.i32 q14, #0\n vmov.i32 q15, #0\n"
        "vmov.i32 q5, #0\n vmov.i32 q6, #0\n"
        "1:\n"
        "ldr %[x], [%[a0]], #4\n"
        "ldr %[y], [%[a1]], #4\n"
        "mov %[n], %[len]\n"
        "2:\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vld1.8 {d0-d1}, [%[x]]!\n"
        "subs %[n], %[n], #16\n"
        "vld1.8 {d2-d3}, [%[y]]!\n"
        "pld [%[w], #192]\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q11, q5\n"           // filter 3 of the previous pass
        "vpadal.s16 q15, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q8, q3\n"
        "vpadal.s16 q12, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q3, d4, d0\n"
        "vmull.s8 q4, d4, d2\n"
        "vmlal.s8 q3, d5, d1\n"
        "vmlal.s8 q4, d5, d3\n"
        "vpadal.s16 q9, q5\n"
        "vpadal.s16 q13, q6\n"
        "vld1.8 {d4-d5}, [%[w]:128]!\n"
        "vmull.s8 q5, d4, d0\n"
        "vmull.s8 q6, d4, d2\n"
        "vpadal.s16 q10, q3\n"
        "vpadal.s16 q14, q4\n"
        "vmlal.s8 q5, d5, d1\n"
        "vmlal.s8 q6, d5, d3\n"
        "bne 2b\n"
        "subs %[runs], %[runs], #1\n"
        "bne 1b\n"
        "vpadal.s16 q11, q5\n"
        "vpadal.s16 q15, q6\n"
        "vpadd.s32 d16, d16, d17\n vpadd.s32 d18, d18, d19\n vpadd.s32 d20, d20, d21\n vpadd.s32 d22, d22, d23\n"
        "vpadd.s32 d24, d24, d25\n vpadd.s32 d26, d26, d27\n vpadd.s32 d28, d28, d29\n vpadd.s32 d30, d30, d31\n"
        "vpadd.s32 d0, d16, d18\n vpadd.s32 d1, d20, d22\n vpadd.s32 d2, d24, d26\n vpadd.s32 d3, d28, d30\n"
        "vst1.32 {d0-d1}, [%[s0]]\n"
        "vst1.32 {d2-d3}, [%[s1]]\n"
        : [x] "=&r"(x), [y] "=&r"(y), [n] "=&r"(n), [a0] "+r"(a0), [a1] "+r"(a1), [w] "+r"(w), [runs] "+r"(runs)
        : [len] "r"(len), [s0] "r"(s0), [s1] "r"(s1)
        : "cc", "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
}
#else
static inline void kernel_i8(const int8_t *const a0[], const int8_t *const a1[], const int8_t *w, int runs, int len, int32_t s0[4], int32_t s1[4]) {
    for (int o = 0; o < 4; o++) s0[o] = s1[o] = 0;
    for (int r = 0; r < runs; r++)
        for (int n = 0; n < len; n += 16)
            for (int o = 0; o < 4; o++, w += 16)
                for (int j = 0; j < 16; j++) {
                    s0[o] += int32_t(w[j]) * a0[r][n + j];
                    s1[o] += int32_t(w[j]) * a1[r][n + j];
                }
}
#endif

// (acc * mul + 2^(sh-1)) >> sh for four channels: the accelerator's requantiser, word for word.
static inline void requant(const int32_t acc[4], const int32_t *bias, const int32_t *mul, const int32_t *shift, int lo, int hi, int32_t out[4]) {
#if defined(__ARM_NEON)
    const int32x4_t a = vaddq_s32(vld1q_s32(acc), vld1q_s32(bias)), m = vld1q_s32(mul), s = vnegq_s32(vld1q_s32(shift));
    const int64x2_t l = vrshlq_s64(vmull_s32(vget_low_s32(a), vget_low_s32(m)), vmovl_s32(vget_low_s32(s)));
    const int64x2_t h = vrshlq_s64(vmull_s32(vget_high_s32(a), vget_high_s32(m)), vmovl_s32(vget_high_s32(s)));
    const int32x4_t v = vcombine_s32(vqmovn_s64(l), vqmovn_s64(h));
    vst1q_s32(out, vminq_s32(vmaxq_s32(v, vdupq_n_s32(lo)), vdupq_n_s32(hi)));
#else
    for (int o = 0; o < 4; o++) {
        const int64_t t = (int64_t(acc[o] + bias[o]) * mul[o] + (int64_t(1) << (shift[o] - 1))) >> shift[o];
        out[o] = int32_t(std::min<int64_t>(std::max<int64_t>(t, lo), hi));
    }
#endif
}

// ---------------------------------------------------------------- float: 4 pixels x 8 outputs
static inline void kernel_f32(const float *const a[4][3], const float *w, int runs, int len, const float *bias, float out[4][8]) {
#if defined(__ARM_NEON)
    w = static_cast<const float *>(__builtin_assume_aligned(w, 16));   // aligned loads take one clock instead of two
    float32x4_t s00 = vld1q_f32(bias), s01 = vld1q_f32(bias + 4), s10 = s00, s11 = s01, s20 = s00, s21 = s01, s30 = s00, s31 = s01;
    for (int r = 0; r < runs; r++) {
        const float *x0 = a[0][r], *x1 = a[1][r], *x2 = a[2][r], *x3 = a[3][r];
        int n = len;
        for (; n >= 2; n -= 2) {
            const float32x2_t v0 = vld1_f32(x0), v1 = vld1_f32(x1), v2 = vld1_f32(x2), v3 = vld1_f32(x3);
            x0 += 2; x1 += 2; x2 += 2; x3 += 2;
            float32x4_t k0 = vld1q_f32(w), k1 = vld1q_f32(w + 4);
            s00 = vmlaq_lane_f32(s00, k0, v0, 0); s10 = vmlaq_lane_f32(s10, k0, v1, 0);
            s20 = vmlaq_lane_f32(s20, k0, v2, 0); s30 = vmlaq_lane_f32(s30, k0, v3, 0);
            s01 = vmlaq_lane_f32(s01, k1, v0, 0); s11 = vmlaq_lane_f32(s11, k1, v1, 0);
            s21 = vmlaq_lane_f32(s21, k1, v2, 0); s31 = vmlaq_lane_f32(s31, k1, v3, 0);
            k0 = vld1q_f32(w + 8); k1 = vld1q_f32(w + 12);
            w += 16;
            s00 = vmlaq_lane_f32(s00, k0, v0, 1); s10 = vmlaq_lane_f32(s10, k0, v1, 1);
            s20 = vmlaq_lane_f32(s20, k0, v2, 1); s30 = vmlaq_lane_f32(s30, k0, v3, 1);
            s01 = vmlaq_lane_f32(s01, k1, v0, 1); s11 = vmlaq_lane_f32(s11, k1, v1, 1);
            s21 = vmlaq_lane_f32(s21, k1, v2, 1); s31 = vmlaq_lane_f32(s31, k1, v3, 1);
        }
        if (n) {
            const float32x4_t k0 = vld1q_f32(w), k1 = vld1q_f32(w + 4);
            w += 8;
            s00 = vmlaq_n_f32(s00, k0, *x0); s01 = vmlaq_n_f32(s01, k1, *x0);
            s10 = vmlaq_n_f32(s10, k0, *x1); s11 = vmlaq_n_f32(s11, k1, *x1);
            s20 = vmlaq_n_f32(s20, k0, *x2); s21 = vmlaq_n_f32(s21, k1, *x2);
            s30 = vmlaq_n_f32(s30, k0, *x3); s31 = vmlaq_n_f32(s31, k1, *x3);
        }
    }
    vst1q_f32(out[0], s00); vst1q_f32(out[0] + 4, s01); vst1q_f32(out[1], s10); vst1q_f32(out[1] + 4, s11);
    vst1q_f32(out[2], s20); vst1q_f32(out[2] + 4, s21); vst1q_f32(out[3], s30); vst1q_f32(out[3] + 4, s31);
#else
    for (int p = 0; p < 4; p++) {
        const float *k = w;
        for (int o = 0; o < 8; o++) out[p][o] = bias[o];
        for (int r = 0; r < runs; r++)
            for (int n = 0; n < len; n++, k += 8)
                for (int o = 0; o < 8; o++) out[p][o] += k[o] * a[p][r][n];
    }
#endif
}

// SiLU of eight values: x / (1 + exp(-x)).
static inline void silu8(float *v) {
#if defined(__ARM_NEON)
    for (int i = 0; i < 8; i += 4) {
        const float32x4_t x = vld1q_f32(v + i);
        const float32x4_t t = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87.f)), vdupq_n_f32(87.f));
        // exp(t) = 2^n * exp(r), n = floor(t / ln 2 + 1/2), |r| <= ln(2) / 2
        float32x4_t f = vmlaq_f32(vdupq_n_f32(0.5f), t, vdupq_n_f32(1.44269504f));
        int32x4_t n = vcvtq_s32_f32(f);
        n = vaddq_s32(n, vreinterpretq_s32_u32(vcgtq_f32(vcvtq_f32_s32(n), f)));
        f = vcvtq_f32_s32(n);
        const float32x4_t r = vmlsq_f32(vmlsq_f32(t, f, vdupq_n_f32(0.693359375f)), f, vdupq_n_f32(-2.12194440e-4f));
        float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
        p = vmlaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
        p = vmlaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
        p = vmlaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
        p = vmlaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
        p = vmlaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
        p = vmlaq_f32(vdupq_n_f32(1.f), p, r);
        p = vmlaq_f32(vdupq_n_f32(1.f), p, r);
        const float32x4_t e = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(n, 23)));
        const float32x4_t d = vaddq_f32(e, vdupq_n_f32(1.f));
        float32x4_t q = vrecpeq_f32(d);
        q = vmulq_f32(q, vrecpsq_f32(d, q));
        q = vmulq_f32(q, vrecpsq_f32(d, q));
        vst1q_f32(v + i, vmulq_f32(x, q));
    }
#else
    for (int i = 0; i < 8; i++) v[i] = v[i] / (1.f + std::exp(-v[i]));
#endif
}

// Largest of n class logits.
static inline int max_i16(const int16_t *z, int n) {
#if defined(__ARM_NEON)
    int16x8_t m = vld1q_s16(z);
    for (int i = 8; i < n; i += 8) m = vmaxq_s16(m, vld1q_s16(z + i));
    int16x4_t h = vpmax_s16(vget_low_s16(m), vget_high_s16(m));
    h = vpmax_s16(h, h);
    h = vpmax_s16(h, h);
    return vget_lane_s16(h, 0);
#else
    return *std::max_element(z, z + n);
#endif
}

}  // namespace y8
