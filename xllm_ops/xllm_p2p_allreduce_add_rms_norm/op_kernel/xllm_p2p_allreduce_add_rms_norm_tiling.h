#ifndef XLLM_P2P_ALLREDUCE_ADD_RMS_NORM_TILING_H
#define XLLM_P2P_ALLREDUCE_ADD_RMS_NORM_TILING_H

#include <cstdint>

struct XllmP2pAllreduceAddRmsNormTilingData {
    uint32_t numTokens;   // T in [1..64]
    uint32_t numCores;    // min(T, 32)
    float    eps;         // RMSNorm epsilon (1e-6f)
};

#endif
