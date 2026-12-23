// What is left for the processor when all convolutions run in the logic (pynq/y8network.py): the pixels of the image, and the
// maxima and upsamplings between the layers. Maps hold unsigned bytes, pixel after pixel, in memory that the DMA of the
// overlay reads and writes; a view is a range of channels inside pixels of `pitch` bytes.
#include "glue.h"

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// Three bytes per pixel -> one 64-bit word per pixel, the format of the accelerator's input.
void y8_pixels(const uint8_t *rgb, uint8_t *out, int count) {
    int i = 0;
#if defined(__ARM_NEON)
    const uint16x8_t none = vdupq_n_u16(0);
    for (; i + 8 <= count; i += 8, rgb += 24, out += 64) {
        const uint8x8x3_t p = vld3_u8(rgb);
        const uint8x8x2_t rg = vzip_u8(p.val[0], p.val[1]);
        const uint16x8x4_t w = {{vreinterpretq_u16_u8(vcombine_u8(rg.val[0], rg.val[1])), vmovl_u8(p.val[2]), none, none}};
        vst4q_u16(reinterpret_cast<uint16_t *>(out), w);
    }
#endif
    for (; i < count; i++, rgb += 3, out += 8) {
        const uint8_t w[8] = {rgb[0], rgb[1], rgb[2], 0, 0, 0, 0, 0};
        std::memcpy(out, w, 8);
    }
}

// Maximum over 5 x 5 pixels with stride 1, first along the rows, then along the columns.
void y8_pool5(const uint8_t *x, uint8_t *y, int pitch, int channels, int n) {
    const size_t c = size_t(channels), row = c * size_t(n);
    std::vector<uint8_t> h(row * size_t(n));
    const auto larger = [c](uint8_t *__restrict q, const uint8_t *__restrict s) { for (size_t i = 0; i < c; i++) q[i] = q[i] > s[i] ? q[i] : s[i]; };
    for (int r = 0; r < n; r++)
        for (int k = 0; k < n; k++) {
            uint8_t *q = &h[row * size_t(r) + c * size_t(k)];
            const uint8_t *s = x + (size_t(r) * size_t(n)) * size_t(pitch);
            std::memcpy(q, s + size_t(k) * size_t(pitch), c);
            for (int d = std::max(0, k - 2); d <= std::min(n - 1, k + 2); d++) if (d != k) larger(q, s + size_t(d) * size_t(pitch));
        }
    for (int r = 0; r < n; r++)
        for (int k = 0; k < n; k++) {
            uint8_t *q = y + (size_t(r) * size_t(n) + size_t(k)) * size_t(pitch);
            std::memcpy(q, &h[row * size_t(r) + c * size_t(k)], c);
            for (int d = std::max(0, r - 2); d <= std::min(n - 1, r + 2); d++) if (d != r) larger(q, &h[row * size_t(d) + c * size_t(k)]);
        }
}

// Every pixel of the n x n map x becomes 2 x 2 pixels of y.
void y8_upsample(const uint8_t *x, int pitch_x, uint8_t *y, int pitch_y, int channels, int n) {
    const size_t c = size_t(channels), line = size_t(pitch_y) * 2 * size_t(n);
    for (int r = 0; r < n; r++, y += line)
        for (int k = 0; k < n; k++, x += pitch_x, y += 2 * pitch_y) {
            std::memcpy(y, x, c);
            std::memcpy(y + pitch_y, x, c);
            std::memcpy(y + line, x, c);
            std::memcpy(y + line + pitch_y, x, c);
        }
}

// A view into another one: only needed with a DMA that has no two-dimensional transfers.
void y8_copy(const uint8_t *x, int pitch_x, uint8_t *y, int pitch_y, int channels, int pixels) {
    for (int i = 0; i < pixels; i++, x += pitch_x, y += pitch_y) std::memcpy(y, x, size_t(channels));
}
