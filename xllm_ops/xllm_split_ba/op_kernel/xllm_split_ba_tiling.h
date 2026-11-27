#ifndef XLLM_SPLIT_BA_TILING_H
#define XLLM_SPLIT_BA_TILING_H

#include <cstdint>

struct XllmSplitBaTilingData {
    uint32_t numTokens;
    uint32_t blockDim;
};

#endif
