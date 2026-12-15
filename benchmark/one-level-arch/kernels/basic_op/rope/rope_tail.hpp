#ifndef SUPERNPU_SOLUTION_ROPE_TAIL_HPP
#define SUPERNPU_SOLUTION_ROPE_TAIL_HPP

#include <common/pto_tileop.hpp>
#include <cstdint>

// Pure tail RoPE: preselected cos/sin [T,64], x/y [T,H,D]. No projection,
// norm, quantization or cache operations. One PE owns complete (token,head)
// rows; all 64 tail lanes are paired locally. Four PEs, no Cube.
inline float rope_bf16_float(__bf16 x) {
    return __builtin_bit_cast(float,
        static_cast<uint32_t>(__builtin_bit_cast(uint16_t, x)) << 16);
}
inline __bf16 rope_float_bf16(float x) {
    uint32_t b = __builtin_bit_cast(uint32_t, x);
    b += 0x7fffU + ((b >> 16) & 1U);
    return __builtin_bit_cast(__bf16, static_cast<uint16_t>(b >> 16));
}

template <typename In, typename Out, bool Inverse, int H, int D>
void rope_tail(const In *x, const float *cos, const float *sin,
               Out *y, int tokens) {
    static_assert(D >= 64 && D % 2 == 0 && H > 0, "tail requires 64 lanes");
    const int pe = static_cast<int>(get_thread_idx());
    for (int row = pe; row < tokens * H; row += 4) {
        const int token = row / H;
        const int64_t base = static_cast<int64_t>(row) * D;
        for (int j = 0; j < D - 64; ++j) {
            if constexpr (sizeof(In) == 2 && sizeof(Out) == 2)
                y[base + j] = x[base + j];
            else if constexpr (sizeof(Out) == 2)
                y[base + j] = rope_float_bf16(x[base + j]);
            else
                y[base + j] = x[base + j];
        }
        for (int pair = 0; pair < 32; ++pair) {
            const int even = D - 64 + pair * 2;
            const int odd = even + 1;
            float a, b;
            if constexpr (sizeof(In) == 2) {
                a = rope_bf16_float(x[base + even]);
                b = rope_bf16_float(x[base + odd]);
            } else {
                a = x[base + even];
                b = x[base + odd];
            }
            const float ce = cos[token * 64 + pair * 2];
            const float co = cos[token * 64 + pair * 2 + 1];
            const float se = sin[token * 64 + pair * 2];
            const float so = sin[token * 64 + pair * 2 + 1];
            const float ye = Inverse ? a * ce + b * se : a * ce - b * se;
            const float yo = Inverse ? b * co - a * so : b * co + a * so;
            if constexpr (sizeof(Out) == 2) {
                y[base + even] = rope_float_bf16(ye);
                y[base + odd] = rope_float_bf16(yo);
            } else {
                y[base + even] = ye;
                y[base + odd] = yo;
            }
        }
    }
}
#endif
