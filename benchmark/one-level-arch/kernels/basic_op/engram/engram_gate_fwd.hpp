#ifndef SUPERNPU_ENGRAM_GATE_FWD_HPP
#define SUPERNPU_ENGRAM_GATE_FWD_HPP

#include <common/pto_tileop.hpp>
#include <cmath>
#include <cstdint>

inline float engram_bf16_to_float(__bf16 value) {
    const uint32_t bits = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, value)) << 16;
    return __builtin_bit_cast(float, bits);
}

inline __bf16 engram_float_to_bf16(float value) {
    uint32_t bits = __builtin_bit_cast(uint32_t, value);
    // Round to nearest, ties to even (not truncation).
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return __builtin_bit_cast(__bf16, static_cast<uint16_t>(bits >> 16));
}

// Four-PE Tile/Vector gate. PE pe owns heads pe, pe+4, ... of each token;
// the three D reductions are local to that PE. Full 256-element strips use TEPL;
// short tails stay scalar.
// Scalar sigmoid/rsqrt and optional intermediate writes remain on the PE.
template <int H, int D, int PE_NUM>
void engram_gate_fwd(const __bf16 *x, const __bf16 *kv, const float *w,
                     const unsigned char *mask, __bf16 *out,
                     float *dot_out, float *gate_out,
                     float *rx_out, float *rk_out,
                     int tokens, float eps, float clamp_value) {
    static_assert(PE_NUM == 4 && H > 0 && D > 0, "four PE and positive shape required");
    using namespace pto;
    using GB = global_tensor<__bf16, RowMajor<-1, -1>>;
    using GF = global_tensor<float, RowMajor<-1, -1>>;
    using TB = Tile<Location::Vec, __bf16, 1, 256, BLayout::RowMajor>;
    using TF = Tile<Location::Vec, float, 1, 256, BLayout::RowMajor>;
    using TS = Tile<Location::Vec, float, 1, 64, BLayout::RowMajor, 1, 1>;
    // PE-private GM staging for Tile reduction results; avoid stack realignment.
    alignas(512) static float partials[PE_NUM * 128];
    const int pe = static_cast<int>(get_thread_idx());
    const float inv_d = 1.0f / static_cast<float>(D);
    const float inv_sqrt_d = 1.0f / __builtin_sqrtf(static_cast<float>(D));
    for (int tok = 0; tok < tokens; ++tok) {
        const __bf16 *v = kv + (static_cast<long>(tok) * (H + 1) + H) * D;
        for (int head = pe; head < H; head += PE_NUM) {
            const __bf16 *xp = x + (static_cast<long>(tok) * H + head) * D;
            __bf16 *yp = out + (static_cast<long>(tok) * H + head) * D;
            if (mask && mask[tok]) {
                if (yp != xp) for (int j = 0; j < D; ++j) yp[j] = xp[j];
                continue;
            }
            const __bf16 *kp = kv + (static_cast<long>(tok) * (H + 1) + head) * D;
            const float *wp = w + head * D;
            float sx = 0.0f, sk = 0.0f, raw = 0.0f;
            int j = 0;
            for (; j < D; ++j) {
                const float a = engram_bf16_to_float(xp[j]);
                const float b = engram_bf16_to_float(kp[j]);
                sx += a * a;
                sk += b * b;
                raw += (a * wp[j]) * b;
            }
            const float rx = 1.0f / __builtin_sqrtf(sx * inv_d + eps);
            const float rk = 1.0f / __builtin_sqrtf(sk * inv_d + eps);
            const float z = raw * rx * rk * inv_sqrt_d;
            const float magnitude = __builtin_sqrtf(fmaxf(fabsf(z), clamp_value));
            const float signed_root = z < 0 ? -magnitude : magnitude;
            const float gate = 1.0f / (1.0f + __builtin_expf(-signed_root));
            if (dot_out) {
                const int idx = tok * H + head;
                dot_out[idx] = raw;
                gate_out[idx] = gate;
                rx_out[idx] = rx;
                rk_out[idx] = rk;
            }
            j = 0;
            for (; j + 256 <= D; j += 256) {
                GB gx(const_cast<__bf16 *>(xp) + j, 1, 256);
                GB gv(const_cast<__bf16 *>(v) + j, 1, 256);
                GB gy(yp + j, 1, 256);
                TB xb, vb, yb;
                TF xf, vf, yf;
                TLOAD(xb, gx);
                TLOAD(vb, gv);
                TCVT(xf, xb);
                TCVT(vf, vb);
                TF gate_tile;
                TEXPANDS(gate_tile, gate);
                TFMA(yf, gate_tile, vf, xf);
                TCVT(yb, yf);
                TSTORE(gy, yb);
            }
            for (; j < D; ++j)
                yp[j] = engram_float_to_bf16(engram_bf16_to_float(xp[j]) + gate * engram_bf16_to_float(v[j]));
        }
        __builtin_linx_sync_core(); // all four heads complete this token
    }
}
#endif
