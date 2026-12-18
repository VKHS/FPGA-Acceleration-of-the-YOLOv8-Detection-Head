// Cycle-accurate simulation of y8_head_core (Verilator). Plays the processor and the DMA engine: sends the packets and
// pixels of one frame, stores what comes back, feeds it to the next layer, compares every word, counts clocks.
//
//   tb_core frame.bin [--start N] [--duty D] [--stall S] [--seed K]
//     start  clocks between the request of a transfer and its first beat (DMA and DDR latency), packets and pixels alike
//     duty   probability that the memory delivers a beat in a given clock
//     stall  probability that the receiving side is not ready in a given clock
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "Vy8_head_core.h"
#include "verilated.h"

static Vy8_head_core *d;
static long now = 0;
static void tick() {
    d->clk = 1;
    d->eval();
    d->clk = 0;
    d->eval();
    now++;
}

int main(int argc, char **argv) {
    const char *path = nullptr;
    int start = 0, seed = 1;
    double duty = 1, stall = 0;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--start")) start = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--duty")) duty = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--stall")) stall = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::atoi(argv[++i]);
        else path = argv[i];
    }
    FILE *f = path ? std::fopen(path, "rb") : nullptr;
    if (!f) { std::puts("usage: tb_core frame.bin"); return 2; }
    auto get = [&]() { uint64_t v; if (std::fread(&v, 8, 1, f) != 1) { std::puts("short file"); std::exit(2); } return v; };
    auto block = [&](size_t n) { std::vector<uint64_t> v(n); if (n && std::fread(v.data(), 8, n, f) != n) { std::puts("short file"); std::exit(2); } return v; };
    if (get() != 0x5938484541443031ULL) { std::puts("bad magic"); return 2; }
    const int layers = int(get());
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);

    d = new Vy8_head_core;
    d->rst = 1;
    d->s_tvalid = 0;
    d->m_tready = 0;
    d->clk = 0;
    for (int i = 0; i < 4; i++) tick();
    d->rst = 0;
    now = 0;
    std::vector<std::vector<uint64_t>> got(layers);
    long words = 0, bad = 0, total = 0;
    std::printf("[");
    for (int l = 0; l < layers; l++) {
        const int64_t src = int64_t(get());
        const size_t np = get(), nx = get(), ne = get();
        const auto packet = block(np), px = src == -1 ? block(nx) : std::vector<uint64_t>();
        const auto expect = block(ne);
        const auto &x = src == -1 ? px : got[src];
        const long t0 = now;
        long run = 0, load = 0, idle = 0, t_out = -1;
        size_t i = 0;
        int wait = start;
        bool last = false, offer = false;
        while (!last || d->o_state != 0) {
            if (now - t0 > 60000000) { std::printf("layer %d hangs in state %d, %zu of %zu words in, %zu out\n", l, d->o_state, i, np + x.size(), got[l].size()); return 1; }
            const bool have = i < np + x.size();
            if (wait > 0) { wait--; offer = false; }
            else if (!offer) offer = have && (duty >= 1 || u(rng) < duty);   // a beat once offered stays
            d->s_tvalid = offer;
            d->s_tdata = offer ? (i < np ? packet[i] : x[i - np]) : 0xDEADBEEFDEADBEEFULL;
            d->m_tready = stall <= 0 || u(rng) >= stall;
            d->eval();
            const bool in = d->s_tvalid && d->s_tready, out = d->m_tvalid && d->m_tready;
            if (d->o_state == 6) run++;
            else if (d->o_state <= 4) load++;
            if (d->o_state == 6 && d->s_tready && !d->s_tvalid) idle++;
            if (out) {
                if (t_out < 0) t_out = now - t0;
                got[l].push_back(d->m_tdata);
                last = d->m_tlast;
            }
            tick();
            if (in) {
                i++;
                offer = false;
                if (i == np) wait = start;
            }
        }
        long b = 0;
        if (i != np + x.size()) { std::fprintf(stderr, "layer %d: %zu of %zu input words taken\n", l, i, np + x.size()); b++; }
        if (got[l].size() != ne) { std::fprintf(stderr, "layer %d: %zu words, expected %zu\n", l, got[l].size(), ne); b++; }
        for (size_t k = 0; k < ne && k < got[l].size(); k++)
            if (got[l][k] != expect[k]) {
                if (b < 4) std::fprintf(stderr, "layer %d word %zu: %016" PRIx64 " expected %016" PRIx64 "\n", l, k, got[l][k], expect[k]);
                b++;
            }
        words += long(ne);
        bad += b;
        total += now - t0;
        std::printf("%s{\"clocks\": %ld, \"run\": %ld, \"load\": %ld, \"words_in\": %zu, \"words_out\": %zu, \"errors\": %ld}", l ? ", " : "",
                    now - t0, run, load, np + x.size(), ne, b);
    }
    std::printf("]\n");
    std::fprintf(stderr, "%ld words compared, %ld differences, %ld clocks\n", words, bad, total);
    delete d;
    return bad != 0;
}
