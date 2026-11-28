#ifndef XLLM_MOE_COMBINE_SHARED_GATE_TILING_H
#define XLLM_MOE_COMBINE_SHARED_GATE_TILING_H

#include <cstdint>

struct XllmMoeCombineSharedGateTilingData {
    uint32_t numTokens;
    uint32_t hasShared;
    uint32_t hasSharedGate;
    uint32_t chunksH;
    uint32_t blockDim;
    uint32_t g2Rows;
};

#endif
