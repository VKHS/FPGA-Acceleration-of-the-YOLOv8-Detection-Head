// The feature-to-box accelerator of the YOLOv8 detection head: parameters, layer descriptor and top function.
// The stream program is documented in y8head/program.py.
#pragma once
#include "types.h"

static const int NI = 8;          // input channels per clock and kernel position
#ifndef Y8_NO
#define Y8_NO 4
#endif
static const int NO = Y8_NO;      // output channels per clock (even: two share every DSP)
static const int NK = 9;          // kernel positions
static const int WDEPTH = 1024;   // addresses of the weight memory
static const int LDEPTH = 512;    // addresses of one line-buffer bank
static const int GDEPTH = 256 / NO;  // output groups of the widest layer
static const int MAX_CAND = 1024;
static const int ACC_W = 25;      // accumulator: the width of the DSP48E1 multiplier port
static const int IDX_W = 11;      // SiLU table address
static const int LOGIT_W = 10;    // box logits (class logits use 8 of them)
static const int LOGIT_F = 4;     // fraction bits of a box logit
static const int EXP_W = 12;      // exponential table word
static const int FRAC = 6;        // fraction bits of a decoded distance

enum { SINK_FEATURE = 0, SINK_CLASS = 1, SINK_BOX = 2 };
enum { GATE_ALL = 0, GATE_CELLS = 1, GATE_DILATED = 2 };

struct Layer {
    uN<10> w, h;
    uN<7> ci, co;
    bool k1, s2;
    uN<2> sink, gate;
    bool compact, lut;
    uN<8> zx;
    uN<2> scale;
    sN<16> thr;
    uN<11> wn;
    uN<9> c2;
};

void y8_head(hls::stream<axis_t> &s_in, hls::stream<axis_t> &m_out);
