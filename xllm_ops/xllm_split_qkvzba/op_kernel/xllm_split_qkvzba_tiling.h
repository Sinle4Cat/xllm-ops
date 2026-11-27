#ifndef XLLM_SPLIT_QKVZBA_TILING_H
#define XLLM_SPLIT_QKVZBA_TILING_H

#include <cstdint>

struct XllmSplitQkvzbaTilingData {
    uint32_t numTokens;
    uint32_t strideCols;
    uint32_t blockDim;
};

#endif
