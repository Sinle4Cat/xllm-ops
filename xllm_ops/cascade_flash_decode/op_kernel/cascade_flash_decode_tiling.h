#ifndef CASCADE_FLASH_DECODE_TILING_H
#define CASCADE_FLASH_DECODE_TILING_H

#include <cstdint>

struct CascadeFlashDecodeTilingData {
    uint32_t mode;          // 0 = SMALL (B<=4), 1 = MED (5<=B<=16), 2 = LARGE_2D (B>=17)
    uint32_t bAct;          // Active batch size (1..64)
    uint32_t btStride;      // block_table.shape[1]
    uint32_t slOff;         // seq_lens base offset (0 eager, 45 ACLGraph)
    uint32_t slStride;      // seq_lens stride (1 eager, 17 ACLGraph)
    uint32_t mPad;          // align16(bAct * 8) -> 16..512
    uint32_t mSlotStride;   // bAct * 16 (2 half-groups per seq * 8 floats 32B-aligned)
    uint32_t numAic;        // Number of AIC blocks (24 on Ascend 910_93)
    uint32_t tailSplits;    // Max Stage-2 Split-KV capacity allocated in workspace
    uint32_t nSplits;       // s1KvSplits + tailSplits
    uint32_t s1BM;          // Stage 1 Q-tile rows: 16 (B<=2), 32 (B=3..4), 64 (B>=5)
    uint32_t s1NumTiles;    // ceil(bAct * 8 / s1BM)
    uint32_t s1GroupTiles;  // Q-tiles per Q-group (<= 2)
    uint32_t s1QGroups;     // 1 (B<=16), 2 (B=17..32), 4 (B=33..64)
    uint32_t s1KvSplits;    // numAic / s1QGroups (24, 12, or 6)
    uint32_t hasGate;       // 1 if optional gate tensor [B, 8, 256] BF16 is provided
    float    scale;         // Attention scale (1 / sqrt(256) = 0.0625f)
    uint32_t numKvBlocks;   // Physical KV cache block capacity (k_cache.shape[0]), preserves 8B alignment
    uint64_t offOPart;      // [nSplits, mPad, 256] FP32
    uint64_t offMPart;      // [nSplits, mSlotStride] FP32
    uint64_t offLPart;      // [nSplits, mSlotStride] FP32
    uint64_t offWsS;        // [numAic, 2, s1BM, 256] FP32  (BN=256 super-tile!)
    uint64_t offWsP;        // [numAic, 2, s1BM, 256] BF16  (BN=256 super-tile!)
    uint64_t offWsO;        // [numAic, 2, s1BM, 256] FP32
    uint64_t offWsMeta;     // [numAic, 256] INT32 (AIV-UB BuildMeta -> AIC CrossCore handoff)
};

#endif // CASCADE_FLASH_DECODE_TILING_H

