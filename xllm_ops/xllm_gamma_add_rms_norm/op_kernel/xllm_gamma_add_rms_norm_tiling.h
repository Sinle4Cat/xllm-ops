#ifndef XLLM_GAMMA_ADD_RMS_NORM_TILING_H
#define XLLM_GAMMA_ADD_RMS_NORM_TILING_H

#include <cstdint>

struct XllmGammaAddRmsNormTilingData {
    uint32_t numTokens;
    uint32_t blockDim;
    float    eps;
};

#endif
