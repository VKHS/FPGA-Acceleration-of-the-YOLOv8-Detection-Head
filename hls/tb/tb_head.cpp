// C simulation of y8_head: feeds packets and compares every returned word with the expected one.
//
// Input file (little-endian 64-bit words):  magic, number of layers, then per layer
//     source (-1: the pixels follow in the file; k >= 0: the words that layer k returned), packet words, pixel words,
//     expected words, then the packet, the pixels (source -1 only) and the expected words.
// A layer whose class filter found nothing lets its three box layers be skipped, as the driver does: source -2.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "y8hls/head.h"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = std::fopen(argv[1], "rb");
    if (!f) { std::perror(argv[1]); return 2; }
    auto get = [&]() { uint64_t v; if (std::fread(&v, 8, 1, f) != 1) { std::puts("short file"); std::exit(2); } return v; };
    auto block = [&](size_t n) { std::vector<uint64_t> v(n); if (n && std::fread(v.data(), 8, n, f) != n) { std::puts("short file"); std::exit(2); } return v; };
    if (get() != 0x5938484541443031ULL) { std::puts("bad magic"); return 2; }
    const int layers = int(get());
    std::vector<std::vector<uint64_t>> got(layers);
    long words = 0, bad = 0;
    for (int l = 0; l < layers; l++) {
        const int64_t src = int64_t(get());
        const size_t np = get(), nx = get(), ne = get();
        const auto packet = block(np), px = src == -1 ? block(nx) : std::vector<uint64_t>();
        const auto expect = block(ne);
        const auto &x = src == -1 ? px : got[src];
        hls::stream<axis_t> in("s_in"), out("m_out");
        for (auto v : packet) in.write(axis(v, false));
        for (auto v : x) in.write(axis(v, false));
        y8_head(in, out);
        long b = 0;
        while (!out.empty()) got[l].push_back(uint64_t(out.read().data));
        if (!in.empty()) { std::printf("layer %d: %zu input words left\n", l, in.size()); b++; }
        if (got[l].size() != ne) { std::printf("layer %d: %zu words, expected %zu\n", l, got[l].size(), ne); b++; }
        for (size_t i = 0; i < ne && i < got[l].size(); i++)
            if (got[l][i] != expect[i]) {
                if (b < 4) std::printf("layer %d word %zu: %016" PRIx64 " expected %016" PRIx64 "\n", l, i, got[l][i], expect[i]);
                b++;
            }
        words += long(ne);
        bad += b;
    }
    std::printf("%ld words compared, %ld differences\n", words, bad);
    return bad != 0;
}
