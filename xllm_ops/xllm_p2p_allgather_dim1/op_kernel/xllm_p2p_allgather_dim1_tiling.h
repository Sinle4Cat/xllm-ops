#ifndef XLLM_P2P_ALLGATHER_DIM1_TILING_H
#define XLLM_P2P_ALLGATHER_DIM1_TILING_H

#include <cstdint>

namespace xllm_p2p_ag_dim1 {
constexpr uint32_t kRingSlots        = 2U;
constexpr uint64_t kSlotElems        = 8388608ULL; // 16 MiB bf16 per slot
constexpr uint64_t kRingBytesPerPeer = static_cast<uint64_t>(kRingSlots) * kSlotElems * 2ULL; // 33,554,432 B
constexpr uint32_t kMaxFlagCores     = 128U;
constexpr uint64_t kFlagUnitI64      = 4ULL;
constexpr uint64_t kFlagStrideI64    = 8ULL;
constexpr uint64_t kFlagBytesPerPeer =
    static_cast<uint64_t>(kMaxFlagCores) * kFlagStrideI64 * sizeof(int64_t); // 8,192 B
constexpr uint64_t kBytesPerPeer     = kRingBytesPerPeer + kFlagBytesPerPeer; // 33,562,624 B
constexpr int64_t  kMinWorldSize     = 2;
constexpr int64_t  kMaxWorldSize     = 8;
} // namespace xllm_p2p_ag_dim1

struct XllmP2pAllgatherDim1TilingData {
    uint32_t numRows;           // T
    uint32_t rowCols;           // C (divisible by 16)
    uint32_t rank;              // 0 or 1 (Key 1 Direct-IPC)
    uint32_t numCores;          // min(maxAiv, 128)
    uint32_t expectedWorldSize; // Expected rank count shared across InferShape / Tiling / Kernel
};

#endif
