/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * Small projections: full-K resident A/B, balanced N16 panels, no split-K.
 */
#ifndef MATMUL_NZ_DECODE_COMPACT_H
#define MATMUL_NZ_DECODE_COMPACT_H

#include "kernel_operator.h"

namespace matmul_nz_decode_compact {
using namespace AscendC;
constexpr uint32_t kM = 16;
constexpr uint32_t kBanks = 2;

template <uint32_t K, uint32_t MaxN, uint32_t LeafK>
__aicore__ inline void Compute(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                               uint32_t n, uint32_t activeCores)
{
    constexpr uint32_t kA1 = kM * K;
    constexpr uint32_t kB1 = MaxN * K;
    constexpr uint32_t kA2Bank = kM * LeafK;
    constexpr uint32_t kB2Bank = MaxN * LeafK;
    static_assert(K % LeafK == 0 && LeafK % 16 == 0, "complete K leaves");
    static_assert(MaxN % 16 == 0 && MaxN <= 128, "small output tile");
    static_assert((kA1 + kB1) * 2 <= 524288, "L1 capacity");
    static_assert(kBanks * kA2Bank * 2 <= 65536, "L0A capacity");
    static_assert(kBanks * kB2Bank * 2 <= 65536, "L0B capacity");
    static_assert(kM * MaxN * 4 <= 131072, "L0C capacity");
    const uint32_t core = GetBlockIdx();
    if (core >= activeCores) return;
    const uint32_t panels = n / 16;
    const uint32_t base = panels / activeCores;
    const uint32_t extra = panels % activeCores;
    const uint32_t owned = base + static_cast<uint32_t>(core < extra);
    const uint32_t firstPanel = core * base + (core < extra ? core : extra);
    const uint32_t maxPanels = MaxN / 16;
    const uint32_t chunks = (owned + maxPanels - 1) / maxPanels;
    const uint32_t chunkBase = owned / chunks;
    const uint32_t chunkExtra = owned % chunks;
    uint32_t firstN = firstPanel * 16;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buffer;
    TBuf<TPosition::B1> b1Buffer;
    TBuf<TPosition::A2> a2Buffer;
    TBuf<TPosition::B2> b2Buffer;
    TBuf<TPosition::CO1> cBuffer;
    pipe.InitBuffer(a1Buffer, kA1 * sizeof(bfloat16_t));
    pipe.InitBuffer(b1Buffer, kB1 * sizeof(bfloat16_t));
    pipe.InitBuffer(a2Buffer, kBanks * kA2Bank * sizeof(bfloat16_t));
    pipe.InitBuffer(b2Buffer, kBanks * kB2Bank * sizeof(bfloat16_t));
    pipe.InitBuffer(cBuffer, kM * MaxN * sizeof(float));
    auto a1 = a1Buffer.Get<bfloat16_t>();
    auto b1 = b1Buffer.Get<bfloat16_t>();
    auto a2 = a2Buffer.Get<bfloat16_t>();
    auto b2 = b2Buffer.Get<bfloat16_t>();
    auto accumulator = cBuffer.Get<float>();
    GlobalTensor<bfloat16_t> ag, bg, yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), kM * K);
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight), K * n);
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), kM * n);
    const auto bReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE1>());
    const auto bFree = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_MTE2>());
    const auto outputReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_FIX>());
    event_t abReady[kBanks], abFree[kBanks];
    SetFlag<HardEvent::MTE1_MTE2>(bFree);
    for (uint32_t bank = 0; bank < kBanks; ++bank) {
        abReady[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
        abFree[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
        SetFlag<HardEvent::M_MTE1>(abFree[bank]);
    }
    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = kM;
    copyA.dValue = K;
    copyA.srcDValue = K;
    copyA.dstNzC0Stride = kM;
    copyA.dstNzNStride = 1;
    DataCopy(a1, ag, copyA);
    LoadData2DParams loadA{};
    loadA.repeatTimes = LeafK / 16;
    loadA.srcStride = 1;
    loadA.dstGap = 0;
    loadA.ifTranspose = false;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t columns = 16 * (chunkBase + static_cast<uint32_t>(chunk < chunkExtra));
        WaitFlag<HardEvent::MTE1_MTE2>(bFree);
        DataCopyParams copyB{};
        copyB.blockCount = 1;
        copyB.blockLen = columns * K / 16;
        // Whole N16 panels are contiguous in [N1,K1,K0,N0].
        DataCopy(b1, bg[firstN * K], copyB);
        SetFlag<HardEvent::MTE2_MTE1>(bReady);
        WaitFlag<HardEvent::MTE2_MTE1>(bReady);
        // The first ready event also orders the preceding full-A copy.
        LoadData2DParams loadB{};
        loadB.repeatTimes = columns / 16;
        loadB.srcStride = K / 16;
        loadB.dstGap = 0;
        loadB.ifTranspose = true;
        for (uint32_t leaf = 0; leaf < K / LeafK; ++leaf) {
            const uint32_t bank = leaf % kBanks;
            const uint32_t kOffset = leaf * LeafK;
            WaitFlag<HardEvent::M_MTE1>(abFree[bank]);
            auto aTile = a2[bank * kA2Bank];
            auto bTile = b2[bank * kB2Bank];
            LoadData(aTile, a1[kOffset * kM], loadA);
#pragma unroll
            for (uint32_t ki = 0; ki < LeafK / 16; ++ki) {
                LoadData(bTile[ki * columns * 16], b1[(kOffset + ki * 16) * 16], loadB);
            }
            SetFlag<HardEvent::MTE1_M>(abReady[bank]);
            if (leaf + 1 == K / LeafK) {
                // Every L1 B read is complete; L0B owns the final leaf.
                SetFlag<HardEvent::MTE1_MTE2>(bFree);
            }
            WaitFlag<HardEvent::MTE1_M>(abReady[bank]);
            MmadParams multiply{};
            multiply.m = kM;
            multiply.n = columns;
            multiply.k = LeafK;
            multiply.cmatrixInitVal = leaf == 0;
            multiply.unitFlag = 0;
            Mmad(accumulator, aTile, bTile, multiply);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(abFree[bank]);
        }
        SetFlag<HardEvent::M_FIX>(outputReady);
        WaitFlag<HardEvent::M_FIX>(outputReady);
        FixpipeParamsV220 store{};
        store.nSize = columns;
        store.mSize = kM;
        store.srcStride = kM;
        store.dstStride = n;
        store.ndNum = 1;
        store.quantPre = QuantMode_t::F322BF16;
        store.unitFlag = 0;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(yg[firstN], accumulator, store);
        // Drain FIX before reusing L0C and starting the next N chunk.
        PipeBarrier<PIPE_ALL>();
        firstN += columns;
    }
    WaitFlag<HardEvent::MTE1_MTE2>(bFree);
    for (uint32_t bank = 0; bank < kBanks; ++bank) {
        WaitFlag<HardEvent::M_MTE1>(abFree[bank]);
        pipe.ReleaseEventID<HardEvent::MTE1_M>(abReady[bank]);
        pipe.ReleaseEventID<HardEvent::M_MTE1>(abFree[bank]);
    }
    pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady);
    pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree);
    pipe.ReleaseEventID<HardEvent::M_FIX>(outputReady);
    pipe.Destroy();
}
} // namespace matmul_nz_decode_compact
#endif
