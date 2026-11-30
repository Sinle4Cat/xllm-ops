#ifndef XLLM_P2P_ALLREDUCE_ADD_RMS_NORM_TILING_H
#define XLLM_P2P_ALLREDUCE_ADD_RMS_NORM_TILING_H

#include <cstdint>

namespace xllm_p2p_ar_rms {
constexpr int64_t  kHiddenSize       = 2048;
constexpr uint32_t kMaxTokens        = 128U;
constexpr uint32_t kMaxRowsPerCore   = 2U;
constexpr uint32_t kMaxChunksPerCore = 2U; // Up to 4 rows/core via pipelined 2-slot single-RTT reuse
constexpr uint32_t kNumSlots         = 8U;
constexpr uint32_t kMaxCores         = 64U;
constexpr uint64_t kFlagUnitI64      = 4ULL;
constexpr uint64_t kFlagStrideI64    = 8ULL;
constexpr uint64_t kDataBytesPerPeer =
    static_cast<uint64_t>(kNumSlots) * kMaxCores * kMaxRowsPerCore * kHiddenSize * 2ULL; // 4,194,304 B
constexpr uint64_t kFlagBytesPerPeer =
    static_cast<uint64_t>(kNumSlots) * kMaxCores * kFlagStrideI64 * sizeof(int64_t);     // 32,768 B
constexpr uint64_t kBytesPerPeer     = kDataBytesPerPeer + kFlagBytesPerPeer;            // 4,227,072 B
constexpr uint32_t kMaxShmemPeers    = 7U;
} // namespace xllm_p2p_ar_rms

struct XllmP2pAllreduceAddRmsNormTilingData {
    uint32_t numTokens;         // T in [1..128]
    uint32_t numCores;          // min(T, min(maxAiv, 64))
    uint32_t maxSupportedPeers; // floor(local_ipc_bytes / kBytesPerPeer), clamped to [1..7]
    float    eps;               // RMSNorm epsilon (1e-6f)
};

#endif
