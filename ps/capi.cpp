// The engine as a shared library for Python (pynq/y8pynq.py, through ctypes).
#include <algorithm>
#include <cstdio>
#include <exception>

#include "engine.h"

namespace {
int copy(const std::vector<y8::Detection> &d, float *out) {      // six floats per detection: x1 y1 x2 y2 score class
    for (const auto &x : d) { const float v[6] = {x.x1, x.y1, x.x2, x.y2, x.score, float(x.cls)}; out = std::copy(v, v + 6, out); }
    return int(d.size());
}
}  // namespace

extern "C" {
void *y8_open(const char *model, int threads) {
    try { return new y8::Engine(model, threads); }
    catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return nullptr; }
}
void y8_close(void *h) { delete static_cast<y8::Engine *>(h); }
int y8_size(void *h) { return static_cast<y8::Engine *>(h)->size(); }
int y8_feature_bytes(void *h, int s) { return int(static_cast<y8::Engine *>(h)->feature_bytes(s)); }
// Backbone and neck on the processor; the feature maps go to the accelerator's three input buffers.
void y8_features(void *h, const uint8_t *rgb, uint8_t *p3, uint8_t *p4, uint8_t *p5) {
    auto *e = static_cast<y8::Engine *>(h);
    e->run(rgb, 1);
    e->feature(0, p3);
    e->feature(1, p4);
    e->feature(2, p5);
}
// The whole detector on the processor. `out` holds 6 * max_det floats.
int y8_detect(void *h, const uint8_t *rgb, float conf, float iou, int max_det, float *out) {
    auto *e = static_cast<y8::Engine *>(h);
    e->run(rgb);
    return copy(e->detect(conf, iou, max_det, false), out);
}
// Candidate records of the accelerator -> detections.
int y8_records(const uint64_t *words, int n, float iou, int max_det, float *out) { return copy(y8::detect_records(words, n, iou, max_det), out); }
}
