#ifndef XLLM_LSE_MERGE_BSH_TND_TILING_H
#define XLLM_LSE_MERGE_BSH_TND_TILING_H

#include <cstdint>

struct XllmLseMergeBshTndTilingData {
    uint32_t numTokens;
    uint32_t blockDim;
    uint32_t hasGate;
};

#endif
