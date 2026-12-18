// A minimal hls::stream for C simulation with a plain C++ compiler. Vitis HLS uses its own header.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <deque>

namespace hls {
template <class T, int DEPTH = 0>
class stream {
    std::deque<T> q;
    const char *name;

public:
    explicit stream(const char *n = "stream") : name(n) {}
    stream(const stream &) = delete;
    bool empty() const { return q.empty(); }
    bool full() const { return false; }
    size_t size() const { return q.size(); }
    void write(const T &v) { q.push_back(v); }
    T read() {
        if (q.empty()) {
            std::fprintf(stderr, "read from empty stream %s\n", name);
            std::abort();
        }
        T v = q.front();
        q.pop_front();
        return v;
    }
};
}  // namespace hls
