#include "kernel_operator.h"
#include "xllm_lse_merge_bsh_tnd_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_lse_merge_bsh_tnd(
    GM_ADDR o1, GM_ADDR lse1, GM_ADDR o2, GM_ADDR lse2, GM_ADDR gate, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmLseMergeBshTndTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    constexpr uint32_t kH = 8U;
    constexpr uint32_t kD = 256U;
    constexpr uint32_t kRowEl = kH * kD;          // 2048 bf16/tok
    constexpr uint32_t kTileT = 3U;               // 3 tokens/tile = 12 KB bursts
    constexpr uint32_t kTileEl = kTileT * kRowEl; // 6144 bf16

    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t toksPer = (T + nblk - 1U) / nblk;
    const uint32_t tStart = cid * toksPer;
    if (tStart >= T) return;
    const uint32_t tEnd = (tStart + toksPer < T) ? (tStart + toksPer) : T;
    const bool hasGate = (td.hasGate != 0U && gate != nullptr);

    // UB: O1[2](24KB) + O2[2](24KB) + G[2](24KB) + Out[2](24KB) + fO1(24KB) + fO2(24KB) + lse/brc(3KB) = 147KB <= 192KB!
    TPipe pipe;
    TBuf<TPosition::VECCALC> bO1_0, bO1_1, bO2_0, bO2_1, bG0, bG1, bOut0, bOut1;
    TBuf<TPosition::VECCALC> bL1Raw0, bL1Raw1, bL2_0, bL2_1;
    TBuf<TPosition::VECCALC> bFO1, bFO2, bL1, bW1, bW2, bM, bBrc1, bBrc2;

    pipe.InitBuffer(bO1_0, kTileEl * 2U);
    pipe.InitBuffer(bO1_1, kTileEl * 2U);
    pipe.InitBuffer(bO2_0, kTileEl * 2U);
    pipe.InitBuffer(bO2_1, kTileEl * 2U);
    pipe.InitBuffer(bG0,   kTileEl * 2U);
    pipe.InitBuffer(bG1,   kTileEl * 2U);
    pipe.InitBuffer(bOut0, kTileEl * 2U);
    pipe.InitBuffer(bOut1, kTileEl * 2U);
    pipe.InitBuffer(bL1Raw0, kH * 8U * 4U);       // 8 heads x 8 floats (32B aligned each)
    pipe.InitBuffer(bL1Raw1, kH * 8U * 4U);
    pipe.InitBuffer(bL2_0, kTileT * kH * 4U);     // 24 floats = 96 B (mult of 32B)
    pipe.InitBuffer(bL2_1, kTileT * kH * 4U);
    pipe.InitBuffer(bFO1, kTileEl * 4U);          // 24 KB
    pipe.InitBuffer(bFO2, kTileEl * 4U);          // 24 KB
    pipe.InitBuffer(bL1,  kTileT * kH * 4U);
    pipe.InitBuffer(bW1,  kTileT * kH * 4U);
    pipe.InitBuffer(bW2,  kTileT * kH * 4U);
    pipe.InitBuffer(bM,   kTileT * kH * 4U);
    pipe.InitBuffer(bBrc1, kTileT * kH * 8U * 4U);
    pipe.InitBuffer(bBrc2, kTileT * kH * 8U * 4U);

    GlobalTensor<bfloat16_t> gmO1, gmO2, gmG, gmOut;
    GlobalTensor<float> gmL1, gmL2;
    gmO1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(o1));
    gmO2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(o2));
    if (hasGate) gmG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
    gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
    gmL1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse1));
    gmL2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse2));

    LocalTensor<bfloat16_t> o1Buf[2]  = {bO1_0.Get<bfloat16_t>(), bO1_1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> o2Buf[2]  = {bO2_0.Get<bfloat16_t>(), bO2_1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> gBuf[2]   = {bG0.Get<bfloat16_t>(),   bG1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> outBuf[2] = {bOut0.Get<bfloat16_t>(), bOut1.Get<bfloat16_t>()};
    LocalTensor<float> l1Raw[2]       = {bL1Raw0.Get<float>(),    bL1Raw1.Get<float>()};
    LocalTensor<float> l2Buf[2]       = {bL2_0.Get<float>(),      bL2_1.Get<float>()};

    auto fO1  = bFO1.Get<float>();
    auto fO2  = bFO2.Get<float>();
    auto l1v  = bL1.Get<float>();
    auto w1v  = bW1.Get<float>();
    auto w2v  = bW2.Get<float>();
    auto mv   = bM.Get<float>();
    auto brc1 = bBrc1.Get<float>();
    auto brc2 = bBrc2.Get<float>();

    const uint32_t numTiles = (tEnd - tStart + kTileT - 1U) / kTileT;
    const BinaryRepeatParams mulRp(1, 1, 0, 32, 32, 1);
    const DataCopyPadExtParams<float> lpad(false, 0, 0, 0.0f);

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    if (hasGate) {
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(3);
    }

    // Prologue: prefetch tile 0
    {
        uint32_t nt0 = (tStart + kTileT <= tEnd) ? kTileT : (tEnd - tStart);
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(o1Buf[0], gmO1[static_cast<uint64_t>(tStart) * kRowEl], nt0 * kRowEl);
        DataCopy(o2Buf[0], gmO2[static_cast<uint64_t>(tStart) * kRowEl], nt0 * kRowEl);
        DataCopy(l2Buf[0], gmL2[static_cast<uint64_t>(tStart) * kH], nt0 * kH);
        DataCopyExtParams lp0(1, static_cast<uint32_t>(nt0 * 4U), 0, 0, 0);
        for (uint32_t h = 0; h < kH; ++h) {
            DataCopyPad(l1Raw[0][h * 8U], gmL1[static_cast<uint64_t>(h) * T + tStart], lp0, lpad);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::MTE2_S>(0);
        if (hasGate) {
            WaitFlag<HardEvent::V_MTE2>(2);
            DataCopy(gBuf[0], gmG[static_cast<uint64_t>(tStart) * kRowEl], nt0 * kRowEl);
            SetFlag<HardEvent::MTE2_V>(2);
        }
    }

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const int32_t evS = static_cast<int32_t>(s);
        const uint32_t t0 = tStart + ti * kTileT;
        const uint32_t nt = (t0 + kTileT <= tEnd) ? kTileT : (tEnd - t0);
        const uint32_t nHeads = nt * kH;
        const uint32_t el = nt * kRowEl;

        if (ti + 1U < numTiles) {
            const uint32_t ns = 1U - s;
            const int32_t evN = static_cast<int32_t>(ns);
            const uint32_t tN = t0 + kTileT;
            const uint32_t ntN = (tN + kTileT <= tEnd) ? kTileT : (tEnd - tN);
            WaitFlag<HardEvent::V_MTE2>(evN);
            DataCopy(o1Buf[ns], gmO1[static_cast<uint64_t>(tN) * kRowEl], ntN * kRowEl);
            DataCopy(o2Buf[ns], gmO2[static_cast<uint64_t>(tN) * kRowEl], ntN * kRowEl);
            DataCopy(l2Buf[ns], gmL2[static_cast<uint64_t>(tN) * kH], ntN * kH);
            DataCopyExtParams lpN(1, static_cast<uint32_t>(ntN * 4U), 0, 0, 0);
            for (uint32_t h = 0; h < kH; ++h) {
                DataCopyPad(l1Raw[ns][h * 8U], gmL1[static_cast<uint64_t>(h) * T + tN], lpN, lpad);
            }
            SetFlag<HardEvent::MTE2_V>(evN);
            SetFlag<HardEvent::MTE2_S>(evN);
            if (hasGate) {
                WaitFlag<HardEvent::V_MTE2>(evN + 2);
                DataCopy(gBuf[ns], gmG[static_cast<uint64_t>(tN) * kRowEl], ntN * kRowEl);
                SetFlag<HardEvent::MTE2_V>(evN + 2);
            }
        }

        WaitFlag<HardEvent::MTE2_S>(evS);
        for (uint32_t i = 0; i < nt; ++i) {
            for (uint32_t h = 0; h < kH; ++h) {
                l1v.SetValue(i * kH + h, l1Raw[s].GetValue(h * 8U + i));
            }
        }
        SetFlag<HardEvent::S_V>(0);

        WaitFlag<HardEvent::MTE2_V>(evS);
        Cast(fO1, o1Buf[s], RoundMode::CAST_NONE, el);
        Cast(fO2, o2Buf[s], RoundMode::CAST_NONE, el);
        WaitFlag<HardEvent::S_V>(0);

        // Clamp mv >= -FLT_MAX and denominator >= 1e-30f so dual-empty (-inf, -inf)
        // produces 0.0f without NaN while leaving EVERY finite FP32 LSE (including -3e38) bit-identical.
        Max(mv, l1v, l2Buf[s], nHeads);
        PipeBarrier<PIPE_V>();
        Maxs(mv, mv, -3.4028234663852886e+38f, nHeads);
        PipeBarrier<PIPE_V>();
        Sub(w1v, l1v, mv, nHeads);
        Sub(w2v, l2Buf[s], mv, nHeads);
        SetFlag<HardEvent::V_MTE2>(evS);
        PipeBarrier<PIPE_V>();
        Exp(w1v, w1v, nHeads);
        Exp(w2v, w2v, nHeads);
        PipeBarrier<PIPE_V>();
        Add(mv, w1v, w2v, nHeads);
        PipeBarrier<PIPE_V>();
        Maxs(mv, mv, 1e-30f, nHeads);
        PipeBarrier<PIPE_V>();
        Div(w1v, w1v, mv, nHeads);
        Div(w2v, w2v, mv, nHeads);
        PipeBarrier<PIPE_V>();

        uint8_t brcRep = static_cast<uint8_t>(nt);
        uint8_t nh8 = static_cast<uint8_t>(nHeads);
        Brcb(brc1, w1v, brcRep, BrcbRepeatParams(1, 8));
        Brcb(brc2, w2v, brcRep, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        Mul(fO1[0],   fO1[0],   brc1, 64, nh8, mulRp);
        Mul(fO1[64],  fO1[64],  brc1, 64, nh8, mulRp);
        Mul(fO1[128], fO1[128], brc1, 64, nh8, mulRp);
        Mul(fO1[192], fO1[192], brc1, 64, nh8, mulRp);
        Mul(fO2[0],   fO2[0],   brc2, 64, nh8, mulRp);
        Mul(fO2[64],  fO2[64],  brc2, 64, nh8, mulRp);
        Mul(fO2[128], fO2[128], brc2, 64, nh8, mulRp);
        Mul(fO2[192], fO2[192], brc2, 64, nh8, mulRp);
        PipeBarrier<PIPE_V>();
        Add(fO1, fO1, fO2, el);
        PipeBarrier<PIPE_V>();

        if (hasGate) {
            WaitFlag<HardEvent::MTE2_V>(evS + 2);
            Cast(fO2, gBuf[s], RoundMode::CAST_NONE, el);
            SetFlag<HardEvent::V_MTE2>(evS + 2);
            PipeBarrier<PIPE_V>();
            Muls(fO2, fO2, -1.0f, el);
            PipeBarrier<PIPE_V>();
            Exp(fO2, fO2, el);
            PipeBarrier<PIPE_V>();
            Adds(fO2, fO2, 1.0f, el);
            PipeBarrier<PIPE_V>();
            Div(fO1, fO1, fO2, el);
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::MTE3_V>(evS);
        Cast(outBuf[s], fO1, RoundMode::CAST_RINT, el);
        SetFlag<HardEvent::V_MTE3>(evS);
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopy(gmOut[static_cast<uint64_t>(t0) * kRowEl], outBuf[s], el);
        SetFlag<HardEvent::MTE3_V>(evS);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    if (hasGate) {
        WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(3);
    }
}
