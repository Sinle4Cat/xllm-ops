#include "kernel_operator.h"
#include "xllm_moe_swiglu_gating_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_moe_swiglu_gating(
    GM_ADDR fused, GM_ADDR swiglu_out, GM_ADDR out_w, GM_ADDR out_idx,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmMoeSwigluGatingTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t rowsPer = (T + nblk - 1U) / nblk;
    const uint32_t rStart = cid * rowsPer;
    if (rStart >= T) return;
    const uint32_t rEnd = (rStart + rowsPer < T) ? (rStart + rowsPer) : T;

    constexpr uint32_t kD = 256U;
    constexpr uint32_t kInD = 768U;
    constexpr uint32_t kK = 8U;
    constexpr uint32_t kTileR = 8U;

    TPipe pipe;
    TBuf<TPosition::VECCALC> bIn0, bIn1, bSw0, bSw1, bOW0, bOW1, bOI0, bOI1;
    TBuf<TPosition::VECCALC> bGate, bUp, bLogit, bTmp, bIdxInit;
    TBuf<TPosition::VECCALC> bSort1, bSort2, bSort3, bTopV, bTopTmp, bBrc, bRowVec;

    pipe.InitBuffer(bIn0, kTileR * kInD * 2U);     // 12 KB
    pipe.InitBuffer(bIn1, kTileR * kInD * 2U);     // 12 KB
    pipe.InitBuffer(bSw0, kTileR * kD * 2U);       // 4 KB
    pipe.InitBuffer(bSw1, kTileR * kD * 2U);       // 4 KB
    pipe.InitBuffer(bOW0, kTileR * kK * 2U);       // 128 B
    pipe.InitBuffer(bOW1, kTileR * kK * 2U);       // 128 B
    pipe.InitBuffer(bOI0, kTileR * kK * 4U);       // 256 B
    pipe.InitBuffer(bOI1, kTileR * kK * 4U);       // 256 B
    pipe.InitBuffer(bGate,  kTileR * kD * 4U);     // 8 KB
    pipe.InitBuffer(bUp,    kTileR * kD * 4U);     // 8 KB
    pipe.InitBuffer(bLogit, kTileR * kD * 4U);     // 8 KB
    pipe.InitBuffer(bTmp,   kTileR * kD * 4U);     // 8 KB
    pipe.InitBuffer(bIdxInit, kD * 4U);            // 1 KB
    pipe.InitBuffer(bSort1, kD * 8U);              // 2 KB
    pipe.InitBuffer(bSort2, kD * 8U);              // 2 KB
    pipe.InitBuffer(bSort3, kD * 8U);              // 2 KB
    pipe.InitBuffer(bTopV,   kTileR * kK * 4U);    // 256 B
    pipe.InitBuffer(bTopTmp, kTileR * kK * 4U);    // 256 B
    pipe.InitBuffer(bBrc,    kTileR * kK * 4U);    // 256 B
    pipe.InitBuffer(bRowVec, 4U * 32U * 4U);       // 512 B

    GlobalTensor<bfloat16_t> gIn, gSw, gW;
    GlobalTensor<int32_t> gI;
    gIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fused));
    gSw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(swiglu_out));
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_w));
    gI.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_idx));

    LocalTensor<bfloat16_t> inBuf[2] = {bIn0.Get<bfloat16_t>(), bIn1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> swBuf[2] = {bSw0.Get<bfloat16_t>(), bSw1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> owBuf[2] = {bOW0.Get<bfloat16_t>(), bOW1.Get<bfloat16_t>()};
    LocalTensor<int32_t>    oiBuf[2] = {bOI0.Get<int32_t>(),    bOI1.Get<int32_t>()};

    auto gF      = bGate.Get<float>();
    auto uF      = bUp.Get<float>();
    auto lF      = bLogit.Get<float>();
    auto tmpF    = bTmp.Get<float>();
    auto idxI32  = bIdxInit.Get<int32_t>();
    auto idxInit = idxI32.ReinterpretCast<uint32_t>();
    auto sort1   = bSort1.Get<float>();
    auto sort2   = bSort2.Get<float>();
    auto sort3   = bSort3.Get<float>();
    auto topV    = bTopV.Get<float>();
    auto topTmp  = bTopTmp.Get<float>();
    auto brc     = bBrc.Get<float>();
    auto rv      = bRowVec.Get<float>();
    auto mRow    = rv[0];
    auto sRow    = rv[32];
    auto oneV    = rv[64];
    auto invRow  = rv[96];

    CreateVecIndex(idxI32, static_cast<int32_t>(0), kD);
    Duplicate(oneV, 1.0f, 32);
    PipeBarrier<PIPE_V>();

    MrgSortSrcList<float> mrg4_a, mrg4_b, mrg2;
    mrg4_a.src1 = sort1[0];       mrg4_a.src2 = sort1[32 * 2];
    mrg4_a.src3 = sort1[64 * 2];  mrg4_a.src4 = sort1[96 * 2];
    mrg4_b.src1 = sort1[128 * 2]; mrg4_b.src2 = sort1[160 * 2];
    mrg4_b.src3 = sort1[192 * 2]; mrg4_b.src4 = sort1[224 * 2];
    mrg2.src1 = sort2[0]; mrg2.src2 = sort2[32 * 2];
    mrg2.src3 = sort2[0]; mrg2.src4 = sort2[0];
    const uint16_t lens4[4] = {8, 8, 8, 8};
    const uint16_t lens2[4] = {8, 8, 0, 0};
    MrgSort4Info info4(lens4, false, 0xF, 1);
    MrgSort4Info info2(lens2, false, 0x3, 1);

    const uint32_t numTiles = (rEnd - rStart + kTileR - 1U) / kTileR;
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    // Prologue: prefetch tile 0
    {
        uint32_t nr0 = (rStart + kTileR <= rEnd) ? kTileR : (rEnd - rStart);
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(inBuf[0], gIn[static_cast<uint64_t>(rStart) * kInD], nr0 * kInD);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const int32_t evS = static_cast<int32_t>(s);
        const uint32_t r0 = rStart + ti * kTileR;
        const uint32_t nr = (r0 + kTileR <= rEnd) ? kTileR : (rEnd - r0);
        const uint32_t nEl = nr * kD;

        if (ti + 1U < numTiles) {
            const uint32_t ns = 1U - s;
            const int32_t evN = static_cast<int32_t>(ns);
            const uint32_t rN = r0 + kTileR;
            const uint32_t nrN = (rN + kTileR <= rEnd) ? kTileR : (rEnd - rN);
            WaitFlag<HardEvent::V_MTE2>(evN);
            DataCopy(inBuf[ns], gIn[static_cast<uint64_t>(rN) * kInD], nrN * kInD);
            SetFlag<HardEvent::MTE2_V>(evN);
        }

        WaitFlag<HardEvent::MTE2_V>(evS);
        for (uint32_t r = 0; r < nr; ++r) {
            Cast(gF[r * kD], inBuf[s][r * kInD],            RoundMode::CAST_NONE, kD);
            Cast(uF[r * kD], inBuf[s][r * kInD + kD],       RoundMode::CAST_NONE, kD);
            Cast(lF[r * kD], inBuf[s][r * kInD + 2U * kD],  RoundMode::CAST_NONE, kD);
        }
        SetFlag<HardEvent::V_MTE2>(evS);
        PipeBarrier<PIPE_V>();

        // 1. Batched FP32 SwiGLU: (gate / (1 + exp(-gate))) * up
        Muls(tmpF, gF, -1.0f, nEl);
        PipeBarrier<PIPE_V>();
        Exp(tmpF, tmpF, nEl);
        PipeBarrier<PIPE_V>();
        Adds(tmpF, tmpF, 1.0f, nEl);
        PipeBarrier<PIPE_V>();
        Div(gF, gF, tmpF, nEl);
        PipeBarrier<PIPE_V>();
        Mul(gF, gF, uF, nEl);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(evS);
        Cast(swBuf[s], gF, RoundMode::CAST_RINT, nEl);
        SetFlag<HardEvent::V_MTE3>(evS + 2);
        WaitFlag<HardEvent::V_MTE3>(evS + 2);
        // Overlap swiglu store with router Top-8 sort!
        DataCopy(gSw[static_cast<uint64_t>(r0) * kD], swBuf[s], nEl);

        // 2. Hardware Sort32 + MrgSort + Extract + Pure Vector Top-8 Softmax!
        auto oI = oiBuf[s];
        for (uint32_t r = 0; r < nr; ++r) {
            auto cur = lF[r * kD];
            Sort32(sort1, cur, idxInit, 8);
            PipeBarrier<PIPE_V>();
            MrgSort<float>(sort2[0], mrg4_a, info4);
            MrgSort<float>(sort2[32 * 2], mrg4_b, info4);
            PipeBarrier<PIPE_V>();
            MrgSort<float>(sort3, mrg2, info2);
            PipeBarrier<PIPE_V>();

            auto exV = bLogit.Get<float>()[r * kD];
            auto exI = bLogit.Get<uint32_t>()[r * kD + 32];
            Extract(exV, exI, sort3, 1);
            PipeBarrier<PIPE_V>();
            DataCopy(topV[r * kK], exV, kK);
            DataCopy(oI.ReinterpretCast<uint32_t>()[r * kK], exI, kK);
            PipeBarrier<PIPE_V>();
        }

        WholeReduceMax(mRow, topV, kK, static_cast<int32_t>(nr), 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Brcb(brc, mRow, 1, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Sub(topTmp, topV, brc, nr * kK);
        PipeBarrier<PIPE_V>();
        Exp(topTmp, topTmp, nr * kK);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sRow, topTmp, kK, static_cast<int32_t>(nr), 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Div(invRow, oneV, sRow, nr);
        PipeBarrier<PIPE_V>();
        Brcb(brc, invRow, 1, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Mul(topV, topTmp, brc, nr * kK);
        PipeBarrier<PIPE_V>();

        if (td.epStart > 0U || td.epEnd < 256U) {
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            const int32_t epS = static_cast<int32_t>(td.epStart);
            const int32_t epE = static_cast<int32_t>(td.epEnd);
            for (uint32_t j = 0U; j < nr * kK; ++j) {
                int32_t eid = oI.GetValue(j);
                if (eid < epS || eid >= epE) {
                    topV.SetValue(j, 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }

        Cast(owBuf[s], topV, RoundMode::CAST_RINT, nr * kK);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopyExtParams wp(1, static_cast<uint32_t>(nr * kK * 2U), 0, 0, 0);
        DataCopyPad(gW[static_cast<uint64_t>(r0) * kK], owBuf[s], wp);
        DataCopy(gI[static_cast<uint64_t>(r0) * kK], oI, nr * kK);
        SetFlag<HardEvent::MTE3_V>(evS);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
