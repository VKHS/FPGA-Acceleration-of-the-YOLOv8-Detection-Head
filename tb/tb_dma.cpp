// The accelerator behind two DMA channels, as a process: the driver test writes commands to stdin and reads replies.
//   1 n w[0..n-1]   memory to stream: n words, the simulation runs until the last one is accepted
//   2               stream to memory: the simulation runs until TLAST; reply: n w[0..n-1]
//   3               reply: clocks so far
#include <cstdint>
#include <cstdio>
#include <vector>

#include "Vy8_head_core.h"
#include "verilated.h"

double sc_time_stamp() { return 0; }

static Vy8_head_core *top;
static uint64_t clocks = 0;
static std::vector<uint64_t> got;
static size_t last = 0;                      // words up to and including the latest TLAST

static void tick(bool offer, uint64_t word, bool &taken) {
    top->s_tvalid = offer;
    top->s_tdata = word;
    top->m_tready = 1;
    top->clk = 0;
    top->eval();
    taken = offer && top->s_tready;
    if (top->m_tvalid) {
        got.push_back(top->m_tdata);
        if (top->m_tlast) last = got.size();
    }
    top->clk = 1;
    top->eval();
    clocks++;
}

int main() {
    top = new Vy8_head_core;
    bool taken;
    top->rst = 1;
    for (int i = 0; i < 8; i++) tick(false, 0, taken);
    top->rst = 0;
    uint64_t op, n;
    while (std::fread(&op, 8, 1, stdin) == 1) {
        if (op == 1) {
            if (std::fread(&n, 8, 1, stdin) != 1) return 1;
            std::vector<uint64_t> w(n);
            if (std::fread(w.data(), 8, n, stdin) != n) return 1;
            uint64_t idle = 0;
            for (size_t i = 0; i < n;) {
                tick(true, w[i], taken);
                if (taken) { i++; idle = 0; }
                else if (++idle > 50000000) { std::fprintf(stderr, "input blocked at word %zu of %zu\n", i, size_t(n)); return 1; }
            }
        } else if (op == 2) {
            for (uint64_t idle = 0; !last; idle++) {
                tick(false, 0, taken);
                if (idle > 50000000) { std::fprintf(stderr, "no TLAST\n"); return 1; }
            }
            n = last;
            std::fwrite(&n, 8, 1, stdout);
            std::fwrite(got.data(), 8, n, stdout);
            got.erase(got.begin(), got.begin() + long(n));
            last = 0;
        } else if (op == 3) {
            std::fwrite(&clocks, 8, 1, stdout);
        }
        std::fflush(stdout);
    }
    return 0;
}
