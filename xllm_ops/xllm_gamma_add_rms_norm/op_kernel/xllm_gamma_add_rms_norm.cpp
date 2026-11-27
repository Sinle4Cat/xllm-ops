#include "kernel_operator.h"
#include "xllm_gamma_add_rms_norm_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_gamma_add_rms_norm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR residual_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmGammaAddRmsNormTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t rowsPer = (T + nblk - 1U) / nblk;
    const uint32_t rStart = cid * rowsPer;
    if (rStart >= T) return;
    const uint32_t rEnd = (rStart + rowsPer < T) ? (rStart + rowsPer) : T;

    constexpr uint32_t kH = 2048U;
    constexpr uint32_t kRows = 3U; // 12 KB bursts; UB = 96 + 8 + 48 + 1 = 153 KB <= 192 KB!

    TPipe pipe;
    TBuf<TPosition::VECCALC> bX0, bX1, bR0, bR1, bY0, bY1, bRO0, bRO1;
    TBuf<TPosition::VECCALC> bG, bXF, bRF, bSq;

    const uint32_t tileBfBytes = kRows * kH * 2U; // 12 KB
    pipe.InitBuffer(bX0,  tileBfBytes);
    pipe.InitBuffer(bX1,  tileBfBytes);
    pipe.InitBuffer(bR0,  tileBfBytes);
    pipe.InitBuffer(bR1,  tileBfBytes);
    pipe.InitBuffer(bY0,  tileBfBytes);
    pipe.InitBuffer(bY1,  tileBfBytes);
    pipe.InitBuffer(bRO0, tileBfBytes);
    pipe.InitBuffer(bRO1, tileBfBytes);
    pipe.InitBuffer(bG,   kH * 4U);            // 8 KB
    pipe.InitBuffer(bXF,  kRows * kH * 4U);    // 24 KB
    pipe.InitBuffer(bRF,  kRows * kH * 4U);    // 24 KB
    pipe.InitBuffer(bSq,  512U);               // 512 B

    GlobalTensor<bfloat16_t> gmX, gmR, gmG, gmY, gmRO;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gmR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gmG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    gmRO.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual_out));

    LocalTensor<bfloat16_t> xBuf[2]  = {bX0.Get<bfloat16_t>(),  bX1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> rBuf[2]  = {bR0.Get<bfloat16_t>(),  bR1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> yBuf[2]  = {bY0.Get<bfloat16_t>(),  bY1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> roBuf[2] = {bRO0.Get<bfloat16_t>(), bRO1.Get<bfloat16_t>()};

    auto gF = bG.Get<float>();
    auto xF = bXF.Get<float>();
    auto rF = bRF.Get<float>();
    auto tmpS = bSq.Get<float>();

    // Load gamma once and pre-add 1.0f (Qwen3.5 zero-centered RMSNorm)
    DataCopy(xBuf[0], gmG, kH);
    SetFlag<HardEvent::MTE2_V>(3);
    WaitFlag<HardEvent::MTE2_V>(3);
    Cast(gF, xBuf[0], RoundMode::CAST_NONE, kH);
    PipeBarrier<PIPE_V>();
    Adds(gF, gF, 1.0f, kH);
    Duplicate(tmpS[112], 1.0f, 8);
    PipeBarrier<PIPE_V>();

    constexpr float kInvH = 1.0f / 2048.0f;
    const uint32_t numTiles = (rEnd - rStart + kRows - 1U) / kRows;

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    // Prologue: prefetch tile 0 into slot 0
    {
        uint32_t nr0 = (rStart + kRows <= rEnd) ? kRows : (rEnd - rStart);
        uint32_t el0 = nr0 * kH;
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(xBuf[0], gmX[static_cast<uint64_t>(rStart) * kH], el0);
        DataCopy(rBuf[0], gmR[static_cast<uint64_t>(rStart) * kH], el0);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const int32_t evS = static_cast<int32_t>(s);
        const uint32_t r = rStart + ti * kRows;
        const uint32_t nr = (r + kRows <= rEnd) ? kRows : (rEnd - r);
        const uint32_t el = nr * kH;

        // Overlapped prefetch of tile ti + 1 into alternate slot!
        if (ti + 1U < numTiles) {
            const uint32_t ns = 1U - s;
            const int32_t evN = static_cast<int32_t>(ns);
            const uint32_t rN = r + kRows;
            const uint32_t nrN = (rN + kRows <= rEnd) ? kRows : (rEnd - rN);
            const uint32_t elN = nrN * kH;
            WaitFlag<HardEvent::V_MTE2>(evN);
            DataCopy(xBuf[ns], gmX[static_cast<uint64_t>(rN) * kH], elN);
            DataCopy(rBuf[ns], gmR[static_cast<uint64_t>(rN) * kH], elN);
            SetFlag<HardEvent::MTE2_V>(evN);
        }

        WaitFlag<HardEvent::MTE2_V>(evS);
        Cast(xF, xBuf[s], RoundMode::CAST_NONE, el);
        Cast(rF, rBuf[s], RoundMode::CAST_NONE, el);
        SetFlag<HardEvent::V_MTE2>(evS);
        PipeBarrier<PIPE_V>();

        Add(xF, xF, rF, el);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(evS);
        Cast(roBuf[s], xF, RoundMode::CAST_RINT, el);
        SetFlag<HardEvent::V_MTE3>(evS + 2);

        // Issue RO store immediately while computing RMSNorm on V-pipe!
        WaitFlag<HardEvent::V_MTE3>(evS + 2);
        DataCopy(gmRO[static_cast<uint64_t>(r) * kH], roBuf[s], el);

        Mul(rF, xF, xF, el);
        PipeBarrier<PIPE_V>();

        for (uint32_t i = 0; i < nr; ++i) {
            WholeReduceSum(tmpS[i * 32U], rF[i * kH], 64, 32, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < nr; ++i) {
            WholeReduceSum(tmpS[96U + i], tmpS[i * 32U], 32, 1, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        Muls(tmpS[96U], tmpS[96U], kInvH, nr);
        PipeBarrier<PIPE_V>();
        Adds(tmpS[96U], tmpS[96U], td.eps, nr);
        PipeBarrier<PIPE_V>();
        Sqrt(tmpS[96U], tmpS[96U], nr);
        PipeBarrier<PIPE_V>();
        Div(tmpS[96U], tmpS[112U], tmpS[96U], nr);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);

        for (uint32_t i = 0; i < nr; ++i) {
            const float invRms = tmpS.GetValue(96U + i);
            Muls(xF[i * kH], xF[i * kH], invRms, kH);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < nr; ++i) {
            Mul(xF[i * kH], xF[i * kH], gF, kH);
        }
        PipeBarrier<PIPE_V>();

        Cast(yBuf[s], xF, RoundMode::CAST_RINT, el);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopy(gmY[static_cast<uint64_t>(r) * kH], yBuf[s], el);
        SetFlag<HardEvent::MTE3_V>(evS);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
