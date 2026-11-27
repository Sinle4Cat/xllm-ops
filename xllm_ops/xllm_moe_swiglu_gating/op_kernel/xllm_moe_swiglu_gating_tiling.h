#ifndef XLLM_MOE_SWIGLU_GATING_TILING_H
#define XLLM_MOE_SWIGLU_GATING_TILING_H

#include <cstdint>

struct XllmMoeSwigluGatingTilingData {
    uint32_t numTokens;
    uint32_t blockDim;
    uint32_t epStart;
    uint32_t epEnd;
};

#endif

