#ifndef XLLM_P2P_ALLGATHER_DIM1_TILING_H
#define XLLM_P2P_ALLGATHER_DIM1_TILING_H

#include <cstdint>

struct XllmP2pAllgatherDim1TilingData {
    uint32_t numRows;   // T
    uint32_t rowCols;   // C (divisible by 16)
    uint32_t rank;      // 0 or 1
    uint32_t numCores;  // 40
};

#endif
