// The processor's part when all convolutions run in the logic, with a C interface for Python (glue.cpp).
#pragma once
#include <cstdint>

extern "C" {
void y8_pixels(const uint8_t *rgb, uint8_t *out, int count);
void y8_pool5(const uint8_t *x, uint8_t *y, int pitch, int channels, int n);
void y8_upsample(const uint8_t *x, int pitch_x, uint8_t *y, int pitch_y, int channels, int n);
void y8_copy(const uint8_t *x, int pitch_x, uint8_t *y, int pitch_y, int channels, int pixels);
}
