// YOLOv8n on the processor alone: model file, operations, post-processing.
// Feature maps are NHWC; a view is a channel range of a buffer (pitch = channels per pixel of that buffer).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace y8 {

struct View { int32_t off, c, pitch, n; };   // byte offset in the arena, channels, channels per pixel, height = width
struct Op {
    int32_t type;                            // 0 convolution, 1 addition, 2 5x5 maximum, 3 nearest upsampling by 2
    View a, b, y;
    int32_t part;                            // 0 backbone, 1 neck, 2 head
    int32_t k, s, act;
    int32_t w, bias, mul, shift, lut;        // byte offsets in the data section
    int32_t zx, bits;                        // zero point (stored as q - 128); logit width of an output layer
    int32_t reserved[16];
};
static_assert(sizeof(Op) == 160, "operation record");

struct Detection { float x1, y1, x2, y2, score; int cls; };

// Greedy non-maximum suppression within each class.
std::vector<Detection> nms(const std::vector<Detection> &cand, float iou, int max_det);
// Candidate records of the accelerator (two 64-bit words each, y8head/program.py) -> detections.
std::vector<Detection> detect_records(const uint64_t *words, int n, float iou = 0.7f, int max_det = 300);

class Engine {
public:
    explicit Engine(const std::string &path, int threads = 1);
    // rgb: size x size x 3 bytes. Runs the 63 convolutions and the operations between them.
    // last_part < 2 stops after the backbone (0) or the neck (1), for profiling.
    void run(const uint8_t *rgb, int last_part = 2);
    // Copies map s of the neck (0: P3, 1: P4, 2: P5) in the accelerator's format: unsigned, pixel by pixel.
    void feature(int s, uint8_t *out) const;
    size_t feature_bytes(int s) const { return size_t(in_[s].n) * in_[s].n * in_[s].c; }
    // Post-processing. `naive` evaluates every sigmoid and every softmax before looking at the threshold.
    std::vector<Detection> detect(float conf, float iou, int max_det, bool naive, int *candidates = nullptr) const;
    const int16_t *logits16(int i) const;    // integer engine: maps 0..2 box, 3..5 class
    const float *logitsf(int i) const;
    int map_size(int i) const { return out_[i].n; }
    int map_channels(int i) const { return out_[i].c; }
    bool integer() const { return integer_; }
    int size() const { return size_; }
    std::vector<double> part_ms;             // wall-clock time of backbone, neck, head in the last run
    size_t arena_bytes() const { return arena_.size(); }

private:
    void conv_i8(const Op &o, int r0, int r1);
    void conv_f32(const Op &o, int r0, int r1);
    void exec(const Op &o);
    bool integer_;
    int size_, threads_;
    std::vector<Op> ops_;
    std::vector<uint8_t> arena_, data_;
    uint8_t *mem_, *dat_;
    View out_[6], in_[3];
};

}  // namespace y8
