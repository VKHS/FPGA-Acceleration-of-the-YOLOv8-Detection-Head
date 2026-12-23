// y8ps model.bin image.rgb [--threads N] [--repeat R] [--conf C] [--naive] [--logits out.bin] [--skip-post] [--last-part P]
//      [--features out.bin]     image.rgb holds size x size x 3 bytes (a letterboxed frame)
// y8ps --records records.bin [--repeat R]    detections from the candidate records of the accelerator
// y8ps --glue case.bin [--idle]              the operations between the layers (sim/glue_case.py), --idle: everything but them
// Prints the detections and the time of each part.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include "engine.h"
#include "glue.h"

static std::vector<char> read_file(const char *path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void print(const std::vector<y8::Detection> &d) {
    for (const auto &x : d) std::printf("%3d %.4f %8.2f %8.2f %8.2f %8.2f\n", x.cls, x.score, x.x1, x.y1, x.x2, x.y2);
}

// Every operation finds cold caches, as after an invalidate, and its result has to be the expected one to the last byte.
static int glue(const char *path, bool idle) {
    const std::vector<char> file = read_file(path);
    std::vector<uint64_t> words((file.size() + 7) / 8);              // aligned
    std::memcpy(words.data(), file.data(), file.size());
    const int32_t *h = reinterpret_cast<const int32_t *>(words.data());
    const int count = *h++;
    const auto align = [](size_t n) { return (n + 7) / 8 * 8; };
    uint8_t *p = reinterpret_cast<uint8_t *>(words.data()) + align(4 + 28 * size_t(count));
    std::vector<uint8_t> other(1 << 20);
    size_t bytes = 0, wrong = 0;
    double ms = 0;
    for (int i = 0; i < count; i++, h += 7) {
        const int kind = h[0], channels = h[1], pitch_a = h[2], pitch_y = h[3], n = h[4];
        const uint8_t *a = p;
        uint8_t *y = p + align(size_t(h[5]));
        const uint8_t *want = y + align(size_t(h[6]));
        p = y + 2 * align(size_t(h[6]));
        for (size_t k = 0; k < other.size(); k += 32) other[k]++;    // everything else leaves both caches
        const auto start = std::chrono::steady_clock::now();
        if (idle) {}
        else if (kind == 1) y8_pool5(a, y, pitch_y, channels, n);
        else if (kind == 2) y8_upsample(a, pitch_a, y, pitch_y, channels, n);
        else if (kind == 3) y8_pixels(a, y, n * n);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        for (int k = 0; k < h[6]; k++) wrong += y[k] != want[k];
        bytes += size_t(h[6]);
    }
    std::printf("%d operations, %zu bytes, %zu differ, %.2f ms\n", count, bytes, wrong, ms);
    return !idle && wrong;
}

int main(int argc, char **argv) {
    if (argc >= 3 && !std::strcmp(argv[1], "--glue")) return glue(argv[2], argc > 3 && !std::strcmp(argv[3], "--idle"));
    if (argc >= 3 && !std::strcmp(argv[1], "--records")) {
        const std::vector<char> raw = read_file(argv[2]);
        std::vector<uint64_t> w(raw.size() / 8);
        std::memcpy(w.data(), raw.data(), w.size() * 8);
        std::vector<y8::Detection> d;
        for (int r = argc == 5 && !std::strcmp(argv[3], "--repeat") ? std::atoi(argv[4]) : 1; r > 0; r--) d = y8::detect_records(w.data(), int(w.size() / 2));
        std::printf("%zu candidates, %zu detections\n", w.size() / 2, d.size());
        print(d);
        return 0;
    }
    if (argc < 3) { std::puts("usage: y8ps model.bin image.rgb [--threads N] [--repeat R] [--conf C] [--naive] [--logits out.bin]"); return 2; }
    int threads = 1, repeat = 1;
    float conf = 0.25f;
    bool naive = false, post = true;
    int last = 2;
    const char *dump = nullptr, *feat = nullptr;
    for (int i = 3; i < argc; i++) {
        if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeat")) repeat = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--conf")) conf = float(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--naive")) naive = true;
        else if (!std::strcmp(argv[i], "--logits")) dump = argv[++i];
        else if (!std::strcmp(argv[i], "--features")) feat = argv[++i];
        else if (!std::strcmp(argv[i], "--skip-post")) post = false;
        else if (!std::strcmp(argv[i], "--last-part")) last = std::atoi(argv[++i]);
    }
    y8::Engine e(argv[1], threads);
    std::vector<char> rgb = read_file(argv[2]);
    if (rgb.size() != size_t(e.size()) * e.size() * 3) { std::printf("expected %d x %d x 3 bytes\n", e.size(), e.size()); return 2; }
    for (int r = 0; r < repeat; r++) {
        e.run(reinterpret_cast<uint8_t *>(rgb.data()), last);
        std::printf("backbone %.1f ms, neck %.1f ms, head %.1f ms\n", e.part_ms[0], e.part_ms[1], e.part_ms[2]);
    }
    if (feat) {
        std::ofstream o(feat, std::ios::binary);
        for (int s = 0; s < 3; s++) {
            std::vector<uint8_t> p(e.feature_bytes(s));
            e.feature(s, p.data());
            o.write(reinterpret_cast<const char *>(p.data()), std::streamsize(p.size()));
        }
    }
    if (dump) {
        std::ofstream o(dump, std::ios::binary);
        for (int i = 0; i < 6; i++) {
            const size_t n = size_t(e.map_size(i)) * e.map_size(i) * e.map_channels(i);
            if (e.integer()) o.write(reinterpret_cast<const char *>(e.logits16(i)), std::streamsize(n * 2));
            else o.write(reinterpret_cast<const char *>(e.logitsf(i)), std::streamsize(n * 4));
        }
    }
    if (post) {
        int n = 0;
        const auto d = e.detect(conf, 0.7f, 300, naive, &n);
        std::printf("%d candidates, %zu detections\n", n, d.size());
        print(d);
    }
}
