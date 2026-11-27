#ifndef XLLM_SPLIT_QKV_RMSNORM_MROPE_TILING_H
#define XLLM_SPLIT_QKV_RMSNORM_MROPE_TILING_H

#include <cstdint>

struct XllmSplitQkvRmsnormMropeTilingData {
    uint32_t numTokens;
    uint32_t numQHeads;
    uint32_t numKvHeads;
    uint32_t blockDim;
    float    eps;
};

#endif
