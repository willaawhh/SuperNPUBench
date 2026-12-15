// =============================================================================
// engram_fused_weight.hpp — Engram 权重融合 bf16 × bf16 -> fp32（one-level-arch）
// =============================================================================
//
//   w_fused[h, d] = float(weight_hidden[h, d]) * float(weight_embed[h, d])
//
// 形状 [H, D] = [4, 5120]，一次性初始化算子，不在推理热路径上。
//
// 映射（见 pto-engram/one-level-arch-implementation.md §4.1）：
//   - 任务 = D/256 个 256 列块；每个块覆盖全部 H 行；
//   - 任务 round-robin 分给 PE（task += PE_NUM）；
//   - 当前兼容 Tile 物理 [8, 256]，有效 [min(H-row,8), 256]（H <= 32）。
//
// GM 视图的列数必须传完整行宽 D：tile 只取 256 列，但跨行 stride 保持 D。
//
// 约束：
//   - D % 256 == 0（宿主断言，本 kernel 用 static_assert 兜底）；
//   - H ∈ [1, 32]（物理行数上限）。
// =============================================================================
#ifndef SUPERNPU_ENGRAM_FUSED_WEIGHT_HPP
#define SUPERNPU_ENGRAM_FUSED_WEIGHT_HPP

#include <common/pto_tileop.hpp>

template <int H, int D, int PE_NUM>
void engram_fused_weight(const __bf16 *weight_hidden, const __bf16 *weight_embed,
                         float *weight_fused) {
    static_assert(H > 0 && H <= 32, "engram_fused_weight: H must be in [1, 32]");
    static_assert(PE_NUM > 0, "engram_fused_weight: PE_NUM must be positive");

    using namespace pto;
    using gm_bf = global_tensor<__bf16, RowMajor<-1, -1>>;
    using gm_f = global_tensor<float, RowMajor<-1, -1>>;
    using tile_bf =
        Tile<Location::Vec, __bf16, 8, 256, BLayout::RowMajor, -1, -1>;
    using tile_f =
        Tile<Location::Vec, float, 8, 256, BLayout::RowMajor, -1, -1>;

    constexpr int kCols = 256;
    static_assert(D % kCols == 0, "engram_fused_weight: D % 256 must be 0");
    constexpr int kTasks = D / kCols;
    const int pe = static_cast<int>(get_thread_idx());
    for (int task = pe; task < kTasks; task += PE_NUM) {
        const int col = task * kCols;
        // 列数传 D（不是 kCols），让 tile 的跨行 stride 与 GM 一致。
        for (int row = 0; row < H; row += 8) {
            const int rows = H - row < 8 ? H - row : 8;
            const int offset = row * D + col;
            gm_bf gh(const_cast<__bf16 *>(weight_hidden) + offset, rows, D);
            gm_bf ge(const_cast<__bf16 *>(weight_embed) + offset, rows, D);
            gm_f go(weight_fused + offset, rows, D);

            tile_bf th(rows, kCols), te(rows, kCols);
            tile_f fh(rows, kCols), fe(rows, kCols), prod(rows, kCols);
            TLOAD(th, gh);
            TLOAD(te, ge);
            TCVT(fh, th);
            TCVT(fe, te);
            TMUL(prod, fh, fe);
            TSTORE(go, prod);
        }
        __builtin_linx_sync_core(); // experimental per-task PE barrier
    }
}

#endif // SUPERNPU_ENGRAM_FUSED_WEIGHT_HPP
