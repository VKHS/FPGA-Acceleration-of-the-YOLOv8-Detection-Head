#include <arm_neon.h>
#include <cstdint>
// the intrinsics version of the same loop, as a compiler schedules it
void kernel(const int8_t *x, const int8_t *y, const int8_t *w, int len, int32x4_t *acc) {
    int32x4_t p0 = acc[0], p1 = acc[1], p2 = acc[2], p3 = acc[3], q0 = acc[4], q1 = acc[5], q2 = acc[6], q3 = acc[7];
    for (int n = len; n > 0; n -= 16) {
        const int8x16_t vx = vld1q_s8(x), vy = vld1q_s8(y);
        x += 16; y += 16;
#define LANE(P, Q) { const int8x16_t k = vld1q_s8(w); w += 16; \
        int16x8_t t = vmull_s8(vget_low_s8(k), vget_low_s8(vx)), u = vmull_s8(vget_low_s8(k), vget_low_s8(vy)); \
        t = vmlal_s8(t, vget_high_s8(k), vget_high_s8(vx)); u = vmlal_s8(u, vget_high_s8(k), vget_high_s8(vy)); \
        P = vpadalq_s16(P, t); Q = vpadalq_s16(Q, u); }
        LANE(p0, q0) LANE(p1, q1) LANE(p2, q2) LANE(p3, q3)
    }
    acc[0] = p0; acc[1] = p1; acc[2] = p2; acc[3] = p3; acc[4] = q0; acc[5] = q1; acc[6] = q2; acc[7] = q3;
}
