#ifndef SUPERNPU_SOLUTION_ROPE_CELLREG_RESIDENT_HPP
#define SUPERNPU_SOLUTION_ROPE_CELLREG_RESIDENT_HPP

#include <common/pto_tileop.hpp>
#include <cstdint>

// Experimental fused-GMM -> RoPE interface.
//
// This implementation deliberately has no pointer to x and no pointer to y:
// the input and output stay in PE-local CellReg Tiles. The only per-token GM
// traffic is the cos/sin table load performed by load_rope_tables().
//
// Required producer layout
// ------------------------
// TSHUF BFLY exchanges CUBE rows, so the preceding GMM must publish the final
// 64 FP32 values in a [32,2] CUBE_M32 Tile with adjacent logical lanes placed
// in adjacent rows:
//
//   logical_lane(r,c) = (r / 2) * 4 + 2 * c + (r % 2)
//
// Thus BFLY distance 1 maps every lane to lane XOR 1. Cos, sin, and sign use
// the same logical-to-Tile layout. If the GMM emits ordinary row-major lane
// order, an explicit layout conversion is still required and must not be
// hidden from the performance accounting.
namespace experimental::rope_cellreg {

using Fp32Tile = VecTileM32<float, 32, 2>;
using U32Tile = VecTileM32<uint32_t, 32, 2>;
using TableGm = pto::global_tensor<float, pto::RowMajor<32, 2>>;

// TSHUF control encoding from PTO ISA v0.58.5:
//   mode = 2 (BFLY), segment code = 0 (two-row segments), boundary = SELF.
// With controls=1, source row = destination row XOR 1.
inline constexpr uint64_t kSwapAdjacentRows = 2ull;

// One-time PE-local context initialization. This is a CellReg operation and
// does not access GM/TLSU. Keep controls alive across all tokens and heads.
inline void init_partner_controls(U32Tile &controls) {
    TEXPANDS(controls, 1u);
}

// Load one token's 64-lane cos/sin table. The two Tiles are reusable by every
// head of that token, so call this once per token rather than once per head.
// The tables in GM must already use the [32,2] producer layout documented
// above; each table is 64 FP32 values = 256 bytes.
inline void load_rope_tables(const float *cos_packed,
                             const float *sin_packed,
                             Fp32Tile &cos_tile,
                             Fp32Tile &sin_tile) {
    TableGm cos_gm(const_cast<float *>(cos_packed));
    TableGm sin_gm(const_cast<float *>(sin_packed));
    TLOAD_CUBE(cos_tile, cos_gm);
    TLOAD_CUBE(sin_tile, sin_gm);
}

// Rotate one resident head.
//
// Inputs:
//   self       GMM output already resident in CellReg.
//   cos_tile   Current token's resident cos table.
//   sin_tile   Current token's resident sin table.
//   sign_tile  Persistent resident [-1,+1,...] table for forward RoPE, or
//              [+1,-1,...] for inverse RoPE, in the same [32,2] layout.
//   controls   Persistent resident U32 Tile initialized once above.
//
// Output:
//   output     A new resident CellReg Tile. No TSTORE is performed.
//
// Hot-path instructions:
//   TSHUF + TMUL + TMUL + TFMA
// There is no TLOAD(self), MGATHER, or TSTORE(output).
inline void rotate_resident_head(Fp32Tile &output,
                                 Fp32Tile &self,
                                 Fp32Tile &cos_tile,
                                 Fp32Tile &sin_tile,
                                 Fp32Tile &sign_tile,
                                 U32Tile &controls) {
    Fp32Tile partner;
    Fp32Tile signed_sin;

    // CellReg -> CellReg: partner[lane] = self[lane XOR 1].
    TSHUF(partner, self, controls, kSwapAdjacentRows);

    // output = self * cos + partner * (sign * sin).
    TMUL(signed_sin, sin_tile, sign_tile);
    TMUL(output, self, cos_tile);
    TFMA(output, partner, signed_sin, output);
}

// Simulator-compatible fused contract: the producer publishes both the
// natural-order Tile and its lane-XOR-1 partner Tile. This avoids TSHUF and
// TPERMUTE, whose non-identity modes currently differ between gfrun and the
// public gfsim model. Both inputs are already resident; this function performs
// no TLSU operation.
//
// Producer contract:
//   self[lane]    = x[lane]
//   partner[lane] = x[lane XOR 1]
//
// Hot-path instructions:
//   TMUL + TMUL + TFMA
inline void rotate_resident_pair(Fp32Tile &output,
                                 Fp32Tile &self,
                                 Fp32Tile &partner,
                                 Fp32Tile &cos_tile,
                                 Fp32Tile &sin_tile,
                                 Fp32Tile &sign_tile) {
    Fp32Tile signed_sin;
    TMUL(signed_sin, sin_tile, sign_tile);
    TMUL(output, self, cos_tile);
    TFMA(output, partner, signed_sin, output);
}

// Example token schedule for H=2 (pseudo-call site):
//
//   U32Tile controls;               // persistent per PE
//   Fp32Tile sign;                  // persistent per PE; prepared by prologue
//   init_partner_controls(controls);
//
//   for (each token assigned to this PE) {
//       Fp32Tile cos_tile, sin_tile;
//       load_rope_tables(cos[token], sin[token], cos_tile, sin_tile);
//
//       Fp32Tile x_head0, x_head1;  // produced directly by preceding GMM
//       Fp32Tile y_head0, y_head1;
//       rotate_resident_head(y_head0, x_head0, cos_tile, sin_tile,
//                            sign, controls);
//       rotate_resident_head(y_head1, x_head1, cos_tile, sin_tile,
//                            sign, controls);
//       // Consume y_head0/y_head1 in CellReg in the following fused stage.
//   }

} // namespace experimental::rope_cellreg

#endif // SUPERNPU_SOLUTION_ROPE_CELLREG_RESIDENT_HPP
