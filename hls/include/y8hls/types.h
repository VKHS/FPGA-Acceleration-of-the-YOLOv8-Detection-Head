// Number types. Under Vitis HLS, or with -DY8_AP_TYPES, sN<W>/uN<W> are ap_int<W>/ap_uint<W>. With a plain C++ compiler
// they are native integers, which makes the C simulation of a whole frame take a second, or, with -DY8_CHECK_WIDTHS,
// integers that stop the program at the first value that does not fit in its declared W bits. A frame that passes the
// checked build never truncates anything, so the three kinds of type produce the same words.
#pragma once
#if defined(__SYNTHESIS__) || defined(Y8_VITIS)
#include <ap_axi_sdata.h>
#include <ap_int.h>
typedef ap_axiu<64, 0, 0, 0> axis_t;
template <int W> using sN = ap_int<W>;
template <int W> using uN = ap_uint<W>;
#else
#include <cstdint>
#include <type_traits>
struct axis_t {
    uint64_t data;
    bool last;
};
#if defined(Y8_AP_TYPES)
#include <ap_int.h>
template <int W> using sN = ap_int<W>;
template <int W> using uN = ap_uint<W>;
#elif defined(Y8_CHECK_WIDTHS)
#include <cstdio>
#include <cstdlib>
template <int W, bool SIGNED>
struct Checked {
    int64_t v;
    Checked() : v(0) {}
    Checked(int64_t x) : v(x) {
        const int64_t lo = SIGNED ? -(int64_t(1) << (W - 1)) : 0, hi = (int64_t(1) << (SIGNED ? W - 1 : W)) - 1;
        if (x < lo || x > hi) {
            std::fprintf(stderr, "value %lld does not fit in %d bits (%s)\n", (long long)x, W, SIGNED ? "signed" : "unsigned");
            std::abort();
        }
    }
    template <int W2, bool S2> Checked(const Checked<W2, S2> &o) : Checked(o.v) {}
    operator int64_t() const { return v; }
};
template <int W> using sN = Checked<W, true>;
template <int W> using uN = typename std::conditional<(W == 64), uint64_t, Checked<(W < 64 ? W : 1), false>>::type;
#else
template <int W> using sN = typename std::conditional<(W <= 32), int32_t, int64_t>::type;
template <int W> using uN = typename std::conditional<(W <= 32), uint32_t, uint64_t>::type;
#endif
#endif
#include <hls_stream.h>

typedef uN<64> word_t;

inline axis_t axis(const word_t &d, bool last) {
#pragma HLS INLINE
    axis_t a;
#if defined(__SYNTHESIS__) || defined(Y8_VITIS)
    a.keep = -1;
    a.strb = -1;
    a.data = d;
#else
    a.data = uint64_t(d);
#endif
    a.last = last;
    return a;
}

// Bits [lo, lo+n) of a 64-bit word.
template <int LO, int N>
inline uN<N> bits(const word_t &w) {
#pragma HLS INLINE
    return uN<N>((uint64_t(w) >> LO) & ((uint64_t(1) << N) - 1));
}
template <int LO, int N>
inline sN<N> sbits(const word_t &w) {
#pragma HLS INLINE
    const int64_t v = int64_t(uint64_t(w) << (64 - LO - N)) >> (64 - N);
    return sN<N>(v);
}
inline uN<8> byte_of(const word_t &w, int i) {
#pragma HLS INLINE
    return uN<8>((uint64_t(w) >> (8 * i)) & 0xFF);
}
template <int W, class T>
inline sN<W> sat(const T &v) {
#pragma HLS INLINE
    const T hi = (T(1) << (W - 1)) - 1, lo = -(T(1) << (W - 1));
    return sN<W>(v > hi ? hi : v < lo ? lo : v);
}
