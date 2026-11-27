#ifndef XLLM_MOE_GATING_TOPK8_TILING_H
#define XLLM_MOE_GATING_TOPK8_TILING_H

#include <cstdint>

struct XllmMoeGatingTopk8TilingData {
    uint32_t numTokens;
    uint32_t blockDim;
};

#endif
