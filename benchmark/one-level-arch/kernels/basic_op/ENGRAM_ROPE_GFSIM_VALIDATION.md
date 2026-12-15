# Engram and RoPE gfsim validation (2026-12-15)

These results use four PEs, seed 1, `core.soc_random=false`, and
`core.soc_default_latency=50`. A cycle count is listed only when the kernel's
internal numerical check passed and `formal_End=1`.

## Validated compatibility implementations

### `rope/rope_xor_gather.hpp`

This GM-backed implementation uses static FP32/BF16 partner byte-offset
tables, a static sign table, and a fixed number of four-PE rounds. Every PE
executes `__builtin_linx_sync_core()` once per round, including PEs whose row
is outside `tokens * H`.

| Case | Cycles | gfsim job |
| --- | ---: | --- |
| KV, T1 H1 D64 | 2,580 | `gfsim-20261215-084704-8162164399ab` |
| KV, T32 H1 D64 | 17,265 | `gfsim-20261215-084707-dca288ed8b63` |
| KV, T32 H2 D64 | 29,069 | `gfsim-20261215-084705-e8fd841a64b3` |
| inverse, T32 H2 D64 | 27,773 | `gfsim-20261215-084717-50bd731e97a9` |

Pre-relocation validated source SHA-256:
`3d25d3ca609dcf4c7b277c0432365e7d0144f40b25d690399dac4ba7bc6eb6a9`.
The current file SHA-256 is
`9cdeae58ec5c700f5510794a080119d293aa19149cea30e1e0ca92c307efaa31`;
the only change is the include path from `solution/rope/rope_tail.hpp` to
`basic_op/rope/rope_tail.hpp`.

### `engram/engram_gate_fwd.hpp`

The three reductions are deliberately scalar. The output update remains
vectorized (`TLOAD`, `TCVT`, `TFMA`, `TCVT`, `TSTORE`), followed by an
all-PE barrier after each token.

| Case | Cycles | gfsim job |
| --- | ---: | --- |
| T1 H4 D5120 | 219,405 | `gfsim-20261215-084702-ebfa7062eb93` |

Two repeat runs also produced 219,405 cycles:
`gfsim-20261215-084938-2a0a568d6365` and
`gfsim-20261215-085110-4cd1bfb55a88`.

Validated source SHA-256:
`2a7fab03ec77a8e4cb1ce13f4e1076da47854fe753d33c66a97e44931de2f82d`.

### `engram/engram_fused_weight.hpp`

This implementation adds an experimental all-PE barrier after each complete
256-column task.

| Case | Cycles | gfsim job |
| --- | ---: | --- |
| H4 D5120 | 5,717 | `gfsim-20261215-005833-6d9c00cfaf1f` |

Validated source SHA-256:
`6a7492b05179e90e54cf2d3fac6c270d82e4886893a1d0dc7d3255672a6a8996`.
The implementation requires `D % 256 == 0`; D160 is not supported and its
failed run is not a performance result.

## CellReg-resident experiment

`rope/rope_cellreg_resident.hpp` is an experimental fused GMM-to-RoPE
interface. It is not a replacement for the validated GM-backed path above.
The public gfsim model currently disagrees with gfrun for non-identity
`TSHUF BFLY` and `TPERMUTE`; the producer-supplied resident-pair probe also
has not reached `formal_End=1`. Consequently, no CellReg cycle count or
speedup is claimed here.
