#ifndef XLLM_FUSED_MOE_DECODE_TILING_H
#define XLLM_FUSED_MOE_DECODE_TILING_H

#include <cstdint>

struct XllmFusedMoeDecodeTilingData {
    uint32_t numTokens;      // T in [1..64]
    uint32_t numAic;         // 20 on 910B3, 24 on 910_9382
    uint32_t hasShared;      // 1 if shared_out provided
    uint32_t hasSharedGate;  // 1 if shared_out + shared_gate_w provided
    uint32_t chunksH;        // Stage-3 AIV hidden splits (1, 2, 4, or 8)
    uint32_t epStart;        // 0 for EP=1; 0 or 128 for EP=2
    uint32_t epEnd;          // 256 for EP=1; 128 or 256 for EP=2
    uint32_t reserved0;
    uint64_t offWsG1;        // [T*8, kW13N] FP32
    uint64_t offWsAct;       // [T*8, kInter] BF16
    uint64_t offWsG2;        // [T*8, 2048] FP32
};

#endif
