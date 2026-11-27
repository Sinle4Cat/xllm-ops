/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * M16/K2048 narrow NZ: one complete K leaf per N16 panel.
 */
#ifndef MATMUL_NZ_DECODE_FULL_LEAF_H
#define MATMUL_NZ_DECODE_FULL_LEAF_H

#include "kernel_operator.h"

namespace matmul_nz_decode_full_leaf {
using namespace AscendC;

template <bool DisableWeightL2 = false, bool SingleColumn = false>
__aicore__ inline void Compute(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                               uint32_t n, uint32_t cores, uint32_t firstBlock = 0)
{
    constexpr uint32_t kM = 16;
    constexpr uint32_t kK = 2048;
    constexpr uint32_t kPanelN = 16;
    constexpr uint32_t kFractals = kK / 16;
    constexpr uint32_t kAElements = kM * kK;
    constexpr uint32_t kBElements = kPanelN * kK;
    constexpr uint32_t kCElements = kM * kPanelN;
    static_assert(kK <= 4095 && kFractals <= 255, "Mmad K / LoadData repeat range");
    static_assert(kAElements * sizeof(bfloat16_t) == 65536, "resident full L0A");
    static_assert(kBElements * sizeof(bfloat16_t) == 65536, "one complete L0B panel");
    static_assert((kAElements + kBElements) * sizeof(bfloat16_t) <= 524288, "L1 capacity");
    static_assert(kCElements * sizeof(float) == 1024, "one independent FP32 panel");

    // The caller assigns one AIC to the scalar. Its weight occupies a full
    // physical NZ panel and its logical output is one contiguous column.
    const uint32_t core = SingleColumn ? 0U : GetBlockIdx() - firstBlock;
    if constexpr (SingleColumn) {
        if (n != 1 || cores != 1) return;
    } else {
        if (cores == 0 || core >= cores || (n != 32 && n != 256)) return;
    }
    const uint32_t panels = SingleColumn ? 1U : n / kPanelN;
    if (core >= panels) return;

    TPipe pipe;
    TBuf<TPosition::A1> a1Buffer;
    TBuf<TPosition::B1> b1Buffer;
    TBuf<TPosition::A2> a2Buffer;
    TBuf<TPosition::B2> b2Buffer;
    TBuf<TPosition::CO1> cBuffer;
    pipe.InitBuffer(a1Buffer, kAElements * sizeof(bfloat16_t));
    pipe.InitBuffer(b1Buffer, kBElements * sizeof(bfloat16_t));
    pipe.InitBuffer(a2Buffer, kAElements * sizeof(bfloat16_t));
    pipe.InitBuffer(b2Buffer, kBElements * sizeof(bfloat16_t));
    pipe.InitBuffer(cBuffer, kCElements * sizeof(float));
    auto a1 = a1Buffer.Get<bfloat16_t>();
    auto b1 = b1Buffer.Get<bfloat16_t>();
    auto a2 = a2Buffer.Get<bfloat16_t>();
    auto b2 = b2Buffer.Get<bfloat16_t>();
    auto accumulator = cBuffer.Get<float>();
    GlobalTensor<bfloat16_t> ag, bg, yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), kAElements);
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight), kBElements * panels);
    if constexpr (DisableWeightL2) {
        bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), kM * n);

    const auto bReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE1>());
    const auto bFree = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_MTE2>());
    const auto abReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
    const auto b2Free = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
    const auto outputReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_FIX>());
    const auto outputFree = static_cast<event_t>(pipe.AllocEventID<HardEvent::FIX_M>());
    SetFlag<HardEvent::MTE1_MTE2>(bFree);
    SetFlag<HardEvent::M_MTE1>(b2Free);
    SetFlag<HardEvent::FIX_M>(outputFree);

    Nd2NzParams copyA{};
    copyA.ndNum = 1;
    copyA.nValue = kM;
    copyA.dValue = kK;
    copyA.srcDValue = kK;
    copyA.dstNzC0Stride = kM;
    copyA.dstNzNStride = 1;
    DataCopy(a1, ag, copyA);

    LoadData2DParams loadA{};
    loadA.repeatTimes = kFractals;
    loadA.srcStride = 1;
    loadA.dstGap = 0;
    loadA.ifTranspose = false;
    LoadData2DParams loadB = loadA;
    loadB.ifTranspose = true;
    DataCopyParams copyB{};
    copyB.blockCount = 1;
    copyB.blockLen = kBElements * sizeof(bfloat16_t) / 32;
    MmadParams multiply{};
    multiply.m = kM;
    multiply.n = SingleColumn ? 1U : kPanelN;
    multiply.k = kK;
    multiply.cmatrixInitVal = true;
    multiply.unitFlag = 0;
    FixpipeParamsV220 store{};
    store.nSize = SingleColumn ? 1U : kPanelN;
    store.mSize = kM;
    store.srcStride = kM;
    store.dstStride = n;
    store.ndNum = 1;
    store.quantPre = QuantMode_t::F322BF16;
    store.unitFlag = 0;

    for (uint32_t panel = core; panel < panels; panel += cores) {
        // B[N1,K1,K0,N0]: a complete N16 panel is one contiguous 64 KiB read.
        // This wait protects B1 only; next-wave GM reads may overlap M/FIX.
        WaitFlag<HardEvent::MTE1_MTE2>(bFree);
        DataCopy(b1, bg[panel * kBElements], copyB);
        SetFlag<HardEvent::MTE2_MTE1>(bReady);
        WaitFlag<HardEvent::MTE2_MTE1>(bReady);
        // The first bReady also orders the preceding full-A MTE2 copy.
        WaitFlag<HardEvent::M_MTE1>(b2Free);
        if (panel == core) {
            LoadData(a2, a1, loadA);
        }
        // 128 consecutive K16 tiles, each transposed separately into L0B.
        LoadData(b2, b1, loadB);
        SetFlag<HardEvent::MTE1_MTE2>(bFree);
        SetFlag<HardEvent::MTE1_M>(abReady);
        WaitFlag<HardEvent::MTE1_M>(abReady);
        // The previous FIX must finish reading L0C before a new C is written.
        WaitFlag<HardEvent::FIX_M>(outputFree);
        Mmad(accumulator, a2, b2, multiply);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(b2Free);
        SetFlag<HardEvent::M_FIX>(outputReady);
        WaitFlag<HardEvent::M_FIX>(outputReady);
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(yg[panel * kPanelN], accumulator, store);
        SetFlag<HardEvent::FIX_M>(outputFree);
    }

    // Consume all final free tokens: B1/L0A/L0B/L0C and output writes are idle.
    WaitFlag<HardEvent::MTE1_MTE2>(bFree);
    WaitFlag<HardEvent::M_MTE1>(b2Free);
    WaitFlag<HardEvent::FIX_M>(outputFree);
    pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady);
    pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree);
    pipe.ReleaseEventID<HardEvent::MTE1_M>(abReady);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(b2Free);
    pipe.ReleaseEventID<HardEvent::M_FIX>(outputReady);
    pipe.ReleaseEventID<HardEvent::FIX_M>(outputFree);
    pipe.Destroy();
}
} // namespace matmul_nz_decode_full_leaf
#endif
