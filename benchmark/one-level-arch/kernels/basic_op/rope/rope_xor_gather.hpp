#ifndef SUPERNPU_SOLUTION_ROPE_XOR_GATHER_HPP
#define SUPERNPU_SOLUTION_ROPE_XOR_GATHER_HPP

#include <common/pto_tileop.hpp>
#include <cstdint>
#include <type_traits>

inline __bf16 rope_xor_float_bf16(float value) {
    uint32_t bits = __builtin_bit_cast(uint32_t, value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return __builtin_bit_cast(__bf16, static_cast<uint16_t>(bits >> 16));
}

// XOR-indexed GM gather, NOT a register butterfly shuffle. Keep this separate
// from the scalar correctness baseline until target-side numerical validation.
template <typename In, typename Out, bool Inverse, int H, int D>
void rope_xor_gather(const In *x, const float *cos, const float *sin,
                     Out *y, int tokens) {
    static_assert(H > 0 && D >= 64);
    static_assert((std::is_same_v<In, float> || std::is_same_v<In, __bf16>) &&
                  (std::is_same_v<Out, float> || std::is_same_v<Out, __bf16>));
    using namespace pto;
    using TF = Tile<Location::Vec, float, 1, 128, BLayout::RowMajor, 1, 64>;
    using TB = Tile<Location::Vec, __bf16, 1, 128, BLayout::RowMajor, 1, 64>;
    using TI = Tile<Location::Vec, uint32_t, 1, 128, BLayout::RowMajor, 1, 64>;
    using GX = global_tensor<In, RowMajor<-1, -1>>;
    using GY = global_tensor<Out, RowMajor<-1, -1>>;
    using GF = global_tensor<float, RowMajor<-1, -1>>;

    const int pe = static_cast<int>(get_thread_idx());
    TI lane, partner_index, byte_offset, parity;
    TCI(lane, 0u);
    TEXPANDS(partner_index, 1u);
    TXOR(partner_index, lane, partner_index);
    alignas(512) static uint32_t offsets_f32[64] = {4u,0u,12u,8u,20u,16u,28u,24u,36u,32u,44u,40u,52u,48u,60u,56u,68u,64u,76u,72u,84u,80u,92u,88u,100u,96u,108u,104u,116u,112u,124u,120u,132u,128u,140u,136u,148u,144u,156u,152u,164u,160u,172u,168u,180u,176u,188u,184u,196u,192u,204u,200u,212u,208u,220u,216u,228u,224u,236u,232u,244u,240u,252u,248u};
    alignas(512) static uint32_t offsets_bf16[64] = {2u,0u,6u,4u,10u,8u,14u,12u,18u,16u,22u,20u,26u,24u,30u,28u,34u,32u,38u,36u,42u,40u,46u,44u,50u,48u,54u,52u,58u,56u,62u,60u,66u,64u,70u,68u,74u,72u,78u,76u,82u,80u,86u,84u,90u,88u,94u,92u,98u,96u,102u,100u,106u,104u,110u,108u,114u,112u,118u,116u,122u,120u,126u,124u};
    global_tensor<uint32_t, RowMajor<-1,-1>> goff_f32(offsets_f32,1,64);
    global_tensor<uint32_t, RowMajor<-1,-1>> goff_bf16(offsets_bf16,1,64);
    if constexpr (sizeof(In) == 2) TLOAD(byte_offset, goff_bf16);
    else TLOAD(byte_offset, goff_f32);
    alignas(512) static float signs[64] = {-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f,-1.0f,1.0f};
    GF gsign(signs, 1, 64);
    TF sign;
    TLOAD(sign, gsign);

    const int total_rows = tokens * H;
    const int rounds = (total_rows + 3) / 4;
    for (int round = 0; round < rounds; ++round) {
        const int row = round * 4 + pe;
        if (row < total_rows) {
        const int token = row / H;
        const int64_t base = static_cast<int64_t>(row) * D;
        // Scalar prefix preserves the baseline's output conversion exactly.
        for (int j = 0; j < D - 64; ++j) {
            if constexpr (std::is_same_v<In, Out>) y[base + j] = x[base + j];
            else y[base + j] = rope_xor_float_bf16(x[base + j]);
        }
        GX gx(const_cast<In *>(x) + base + D - 64, 1, 64);
        GY gy(y + base + D - 64, 1, 64);
        GF gc(const_cast<float *>(cos) + token * 64, 1, 64);
        GF gs(const_cast<float *>(sin) + token * 64, 1, 64);
        TF self, other, ct, st, signed_sin, rotated;
        if constexpr (std::is_same_v<In, float>) {
            TLOAD(self, gx);
            MGATHER(other, gx, byte_offset);
        } else {
            TB self_b, other_b;
            TLOAD(self_b, gx);
            MGATHER(other_b, gx, byte_offset);
            TCVT(self, self_b);
            TCVT(other, other_b);
        }
        TLOAD(ct, gc);
        TLOAD(st, gs);
        TMUL(signed_sin, st, sign);
        if constexpr (Inverse) { TF zero; TEXPANDS(zero, 0.0f); TSUB(signed_sin, zero, signed_sin); }
        TMUL(rotated, self, ct);
        TFMA(rotated, other, signed_sin, rotated);
        if constexpr (std::is_same_v<Out, float>) {
            TSTORE(gy, rotated);
        } else {
            TB out_b;
            TCVT(out_b, rotated);
            TSTORE(gy, out_b);
        }
        }
        __builtin_linx_sync_core(); // every PE, every logical round
    }
}
#endif
