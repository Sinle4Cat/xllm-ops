/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * AICore 2201. B is the existing NZ of mathematical B[K,N].
 * Its physical order is [N/16,K/16,K0,N0], without a separate packed copy.
 */
#ifndef MATMUL_NZ_DECODE_WIDE_H
#define MATMUL_NZ_DECODE_WIDE_H

#include "kernel_operator.h"

namespace matmul_nz_decode_wide {
using namespace AscendC;
constexpr uint32_t kM = 16;
constexpr uint32_t kK = 2048;

template <uint32_t BN, uint32_t StageK>
__aicore__ inline void CopyWeight(const LocalTensor<bfloat16_t>& destination,
                                  const GlobalTensor<bfloat16_t>& weight,
                                  uint32_t firstN, uint32_t segment)
{
    // Each N16 panel contains all K. Copy StageK*16 elements per panel.
    DataCopyParams copy{};
    copy.blockCount = BN / 16;
    copy.blockLen = StageK;
    copy.srcStride = kK - StageK;
    copy.dstStride = 0;
    const uint32_t offset = firstN * kK + segment * StageK * 16;
    DataCopy(destination, weight[offset], copy);
}

template <uint32_t BN, uint32_t LeafK, uint32_t StageK>
__aicore__ inline void LoadWeight(const LocalTensor<bfloat16_t>& destination,
                                  const LocalTensor<bfloat16_t>& source)
{
    // zN -> nZ, matching CATLASS AtlasA2 CopyL1ToL0B's BF16 transpose.
    // L1: [N1,StageK1,K0,N0]; L0B: [LeafK1,N1,N0,K0].
    LoadData2DParams load{};
    load.repeatTimes = BN / 16;
    load.srcStride = StageK / 16;
    load.dstGap = 0;
    load.ifTranspose = true;
#pragma unroll
    for (uint32_t ki = 0; ki < LeafK / 16; ++ki) {
        LoadData(destination[ki * BN * 16], source[ki * 256], load);
    }
}

template <uint32_t BN, uint32_t LeafK, uint32_t StageK, uint32_t WeightBanks, bool DisableWeightL2 = false>
__aicore__ inline void Compute(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                               uint32_t n, uint32_t activeCores, uint32_t firstBlock = 0)
{
    constexpr uint32_t kSegments = kK / StageK;
    constexpr uint32_t kInner = StageK / LeafK;
    constexpr uint32_t kAbBanks = 2;
    constexpr uint32_t kA1 = kM * kK;
    constexpr uint32_t kB1Bank = BN * StageK;
    constexpr uint32_t kA2Bank = kM * LeafK;
    constexpr uint32_t kB2Bank = BN * LeafK;
    static_assert(kK % StageK == 0 && StageK % LeafK == 0, "exact K partition");
    static_assert(WeightBanks >= 2 && WeightBanks <= 3, "explicit L1 prefetch depth");
    static_assert((kA1 + WeightBanks * kB1Bank) * 2 <= 524288, "L1 capacity");
    static_assert(kAbBanks * kA2Bank * 2 <= 65536, "L0A capacity");
    static_assert(kAbBanks * kB2Bank * 2 <= 65536, "L0B capacity");
    static_assert(kM * BN * 4 <= 131072, "L0C capacity");
    const uint32_t core = GetBlockIdx() - firstBlock;
    if (core >= activeCores) return;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buffer;
    TBuf<TPosition::B1> b1Buffer;
    TBuf<TPosition::A2> a2Buffer;
    TBuf<TPosition::B2> b2Buffer;
    TBuf<TPosition::CO1> cBuffer;
    pipe.InitBuffer(a1Buffer, kA1 * sizeof(bfloat16_t));
    pipe.InitBuffer(b1Buffer, WeightBanks * kB1Bank * sizeof(bfloat16_t));
    pipe.InitBuffer(a2Buffer, kAbBanks * kA2Bank * sizeof(bfloat16_t));
    pipe.InitBuffer(b2Buffer, kAbBanks * kB2Bank * sizeof(bfloat16_t));
    pipe.InitBuffer(cBuffer, kM * BN * sizeof(float));
    auto a1 = a1Buffer.Get<bfloat16_t>();
    auto b1 = b1Buffer.Get<bfloat16_t>();
    auto a2 = a2Buffer.Get<bfloat16_t>();
    auto b2 = b2Buffer.Get<bfloat16_t>();
    auto accumulator = cBuffer.Get<float>();
    GlobalTensor<bfloat16_t> ag, bg, yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), kM * kK);
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight), kK * n);
    if constexpr (DisableWeightL2) {
        bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), kM * n);

    event_t bReady[WeightBanks], bFree[WeightBanks];
    event_t abReady[kAbBanks], abFree[kAbBanks];
    for (uint32_t bank = 0; bank < WeightBanks; ++bank) {
        bReady[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE1>());
        bFree[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_MTE2>());
        SetFlag<HardEvent::MTE1_MTE2>(bFree[bank]);
    }
    for (uint32_t bank = 0; bank < kAbBanks; ++bank) {
        abReady[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
        abFree[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
        SetFlag<HardEvent::M_MTE1>(abFree[bank]);
    }
    const auto outputReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_FIX>());

    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = kM;
    copyA.dValue = kK;
    copyA.srcDValue = kK;
    copyA.dstNzC0Stride = kM;
    copyA.dstNzNStride = 1;
    DataCopy(a1, ag, copyA);
    // The first bReady event also orders this preceding full-A copy.
    LoadData2DParams loadA{};
    loadA.repeatTimes = LeafK / 16;
    loadA.srcStride = 1;
    loadA.dstGap = 0;
    loadA.ifTranspose = false;

    for (uint32_t tile = core; tile < n / BN; tile += activeCores) {
        const uint32_t firstN = tile * BN;
        for (uint32_t bank = 0; bank < WeightBanks; ++bank) {
            WaitFlag<HardEvent::MTE1_MTE2>(bFree[bank]);
            CopyWeight<BN, StageK>(b1[bank * kB1Bank], bg, firstN, bank);
            SetFlag<HardEvent::MTE2_MTE1>(bReady[bank]);
        }
        for (uint32_t segment = 0; segment < kSegments; ++segment) {
            const uint32_t bank = segment % WeightBanks;
            WaitFlag<HardEvent::MTE2_MTE1>(bReady[bank]);
#pragma unroll
            for (uint32_t inner = 0; inner < kInner; ++inner) {
                const uint32_t abBank = (segment * kInner + inner) % kAbBanks;
                WaitFlag<HardEvent::M_MTE1>(abFree[abBank]);
                auto aTile = a2[abBank * kA2Bank];
                auto bTile = b2[abBank * kB2Bank];
                LoadData(aTile, a1[(segment * StageK + inner * LeafK) * kM], loadA);
                LoadWeight<BN, LeafK, StageK>(bTile, b1[bank * kB1Bank + inner * LeafK * 16]);
                SetFlag<HardEvent::MTE1_M>(abReady[abBank]);
                if (inner + 1 == kInner) {
                    // Only MTE1's final A/B reads release this L1 bank.
                    SetFlag<HardEvent::MTE1_MTE2>(bFree[bank]);
                    if (segment + WeightBanks < kSegments) {
                        WaitFlag<HardEvent::MTE1_MTE2>(bFree[bank]);
                        CopyWeight<BN, StageK>(b1[bank * kB1Bank], bg, firstN, segment + WeightBanks);
                        SetFlag<HardEvent::MTE2_MTE1>(bReady[bank]);
                    }
                }
                WaitFlag<HardEvent::MTE1_M>(abReady[abBank]);
                MmadParams multiply{};
                multiply.m = kM;
                multiply.n = BN;
                multiply.k = LeafK;
                multiply.cmatrixInitVal = segment == 0 && inner == 0;
                multiply.unitFlag = 0;
                Mmad(accumulator, aTile, bTile, multiply);
                if constexpr ((kM / 16) * (BN / 16) < 10) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(abFree[abBank]);
            }
        }
        SetFlag<HardEvent::M_FIX>(outputReady);
        WaitFlag<HardEvent::M_FIX>(outputReady);
        FixpipeParamsV220 store{};
        store.nSize = BN;
        store.mSize = kM;
        store.srcStride = kM;
        store.dstStride = n;
        store.ndNum = 1;
        store.quantPre = QuantMode_t::F322BF16;
        store.unitFlag = 0;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(yg[firstN], accumulator, store);
        // Serialize the L0C store before reusing it for another N tile.
        PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t bank = 0; bank < WeightBanks; ++bank) {
        WaitFlag<HardEvent::MTE1_MTE2>(bFree[bank]);
        pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady[bank]);
        pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree[bank]);
    }
    for (uint32_t bank = 0; bank < kAbBanks; ++bank) {
        WaitFlag<HardEvent::M_MTE1>(abFree[bank]);
        pipe.ReleaseEventID<HardEvent::MTE1_M>(abReady[bank]);
        pipe.ReleaseEventID<HardEvent::M_MTE1>(abFree[bank]);
    }
    pipe.ReleaseEventID<HardEvent::M_FIX>(outputReady);
    pipe.Destroy();
}
} // namespace matmul_nz_decode_wide
#endif
