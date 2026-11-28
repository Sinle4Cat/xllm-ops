#include "kernel_operator.h"
#include "xllm_split_qkv_rmsnorm_mrope_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_split_qkv_rmsnorm_mrope(
    GM_ADDR qkvg, GM_ADDR q_weight, GM_ADDR k_weight,
    GM_ADDR cos_sin, GM_ADDR gather_pattern,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR gate_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmSplitQkvRmsnormMropeTilingData);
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
    constexpr uint32_t kRope = 64U;
    constexpr uint32_t kHalfRope = 32U;
    constexpr uint32_t kCsCols = 192U; // 3 * 64
    constexpr uint32_t kMaxQ = 16U;
    constexpr uint32_t kMaxKV = 4U;

    const uint32_t nq = td.numQHeads;
    const uint32_t nkv = td.numKvHeads;
    const uint32_t qEl = nq * kD;
    const uint32_t kvEl = nkv * kD;
    const uint32_t rowEl = 2U * qEl + 2U * kvEl;

    // Double-buffered UB layout (max <= 140 KB << 192 KB)
    TPipe pipe;
    TBuf<TPosition::VECCALC> bIn0, bIn1, bCs0, bCs1;
    TBuf<TPosition::VECCALC> bOutQ0, bOutQ1, bOutK0, bOutK1;
    TBuf<TPosition::VECCALC> bPat, bWQ, bWK, bGath, bCsF;
    TBuf<TPosition::VECCALC> bHeadF, bSqF, bRed, bRms, bBrc, bRopeTmp;

    const uint32_t inBytes = rowEl * 2U;
    pipe.InitBuffer(bIn0, inBytes);
    pipe.InitBuffer(bIn1, inBytes);
    pipe.InitBuffer(bCs0, 256U * 2U);
    pipe.InitBuffer(bCs1, 256U * 2U);
    pipe.InitBuffer(bOutQ0, qEl * 2U);
    pipe.InitBuffer(bOutQ1, qEl * 2U);
    pipe.InitBuffer(bOutK0, kvEl * 2U);
    pipe.InitBuffer(bOutK1, kvEl * 2U);

    pipe.InitBuffer(bPat, 256U * 4U);
    pipe.InitBuffer(bWQ, kD * 4U);
    pipe.InitBuffer(bWK, kD * 4U);
    pipe.InitBuffer(bGath, 256U * 2U);
    pipe.InitBuffer(bCsF, kRope * 4U);

    const uint32_t maxHeads = (nq > nkv) ? nq : nkv;
    pipe.InitBuffer(bHeadF, maxHeads * kD * 4U);
    pipe.InitBuffer(bSqF,   maxHeads * kD * 4U);
    pipe.InitBuffer(bRed,   maxHeads * 32U * 4U);
    pipe.InitBuffer(bRms,   32U * 4U);
    pipe.InitBuffer(bBrc,   kMaxQ * 8U * 4U);
    pipe.InitBuffer(bRopeTmp, 4U * kMaxQ * kHalfRope * 4U); // 4 buffers of [maxQ, 32] f32

    GlobalTensor<bfloat16_t> gmIn, gmWQ, gmWK, gmCs, gmQ, gmK, gmV, gmG;
    GlobalTensor<int32_t> gmPat;
    gmIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvg));
    gmWQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_weight));
    gmWK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_weight));
    gmCs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_sin));
    gmPat.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gather_pattern));
    gmQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out));
    gmK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out));
    gmV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_out));
    gmG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out));

    LocalTensor<bfloat16_t> inBuf[2]   = {bIn0.Get<bfloat16_t>(), bIn1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> csBuf[2]   = {bCs0.Get<bfloat16_t>(), bCs1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> outQBuf[2] = {bOutQ0.Get<bfloat16_t>(), bOutQ1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> outKBuf[2] = {bOutK0.Get<bfloat16_t>(), bOutK1.Get<bfloat16_t>()};

    auto patI32 = bPat.Get<int32_t>();
    auto patU32 = patI32.ReinterpretCast<uint32_t>();
    auto wQF = bWQ.Get<float>();
    auto wKF = bWK.Get<float>();
    auto gathBf = bGath.Get<bfloat16_t>();
    auto csF = bCsF.Get<float>();
    auto headF = bHeadF.Get<float>();
    auto sqF = bSqF.Get<float>();
    auto redF = bRed.Get<float>();
    auto rmsF = bRms.Get<float>();
    auto brcF = bBrc.Get<float>();
    auto ropeTmp = bRopeTmp.Get<float>();

    const uint32_t rtStride = kMaxQ * kHalfRope;
    auto tmpA = ropeTmp[0];
    auto tmpB = ropeTmp[rtStride];
    auto tmpC = ropeTmp[2U * rtStride];
    auto tmpD = ropeTmp[3U * rtStride];

    // Load constant gather pattern (64 entries only, avoids over-reading [64] tensors) & Q/K weights once per core
    DataCopy(patI32, gmPat, kRope);
    DataCopy(inBuf[0][0],  gmWQ, kD);
    DataCopy(inBuf[0][kD], gmWK, kD);
    SetFlag<HardEvent::MTE2_S>(3);
    SetFlag<HardEvent::MTE2_V>(3);
    WaitFlag<HardEvent::MTE2_S>(3);
    constexpr int32_t kMaxCsByteOff = static_cast<int32_t>(kCsCols * sizeof(bfloat16_t)); // 384 bytes
    for (uint32_t i = 0U; i < kRope; ++i) {
        int32_t off = patI32.GetValue(i);
        if (off < 0 || off >= kMaxCsByteOff || (off & 1) != 0) {
            patI32.SetValue(i, 0);
        }
    }
    SetFlag<HardEvent::S_V>(3);
    WaitFlag<HardEvent::S_V>(3);
    WaitFlag<HardEvent::MTE2_V>(3);
    Cast(wQF, inBuf[0][0],  RoundMode::CAST_NONE, kD);
    Cast(wKF, inBuf[0][kD], RoundMode::CAST_NONE, kD);
    Duplicate(rmsF[16], 1.0f, 16);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);

    constexpr float kInvD = 1.0f / 256.0f;
    const BinaryRepeatParams mulScaleRp(1, 1, 0, 32, 32, 1);
    const BinaryRepeatParams mulWeightRp(1, 1, 1, 32, 32, 0);
    const BinaryRepeatParams ropeMulRp(1, 1, 1, 4, 32, 0);
    const BinaryRepeatParams ropeOutRp(1, 1, 1, 32, 4, 4);

    // Prime slot 0 & slot 1 free flags
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    // Prologue: prefetch row rStart into slot 0
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    DataCopy(inBuf[0], gmIn[static_cast<uint64_t>(rStart) * rowEl], rowEl);
    DataCopy(csBuf[0], gmCs[static_cast<uint64_t>(rStart) * kCsCols], kCsCols);
    SetFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::MTE2_MTE3>(0);

    for (uint32_t r = rStart; r < rEnd; ++r) {
        const uint32_t s = (r - rStart) & 1U;
        const int32_t evS = static_cast<int32_t>(s);

        // Overlapped prefetch of r + 1 into alternate slot (1 - s)!
        if (r + 1U < rEnd) {
            const uint32_t ns = 1U - s;
            const int32_t evN = static_cast<int32_t>(ns);
            WaitFlag<HardEvent::V_MTE2>(evN);
            WaitFlag<HardEvent::MTE3_MTE2>(evN);
            DataCopy(inBuf[ns], gmIn[static_cast<uint64_t>(r + 1U) * rowEl], rowEl);
            DataCopy(csBuf[ns], gmCs[static_cast<uint64_t>(r + 1U) * kCsCols], kCsCols);
            SetFlag<HardEvent::MTE2_V>(evN);
            SetFlag<HardEvent::MTE2_MTE3>(evN);
        }

        // Passthrough G & V DMA out directly from inBuf[s] (overlapped with V-pipe!)
        WaitFlag<HardEvent::MTE2_MTE3>(evS);
        DataCopy(gmG[static_cast<uint64_t>(r) * qEl],  inBuf[s][qEl],          qEl);
        DataCopy(gmV[static_cast<uint64_t>(r) * kvEl], inBuf[s][2U * qEl + kvEl], kvEl);
        SetFlag<HardEvent::MTE3_MTE2>(evS);

        // V-pipe: assemble cos/sin via hardware Gather on uint16 view of bf16
        WaitFlag<HardEvent::MTE2_V>(evS);
        Gather(gathBf.ReinterpretCast<uint16_t>(),
               csBuf[s].ReinterpretCast<uint16_t>(),
               patU32, 0U, kRope);
        PipeBarrier<PIPE_V>();
        Cast(csF, gathBf, RoundMode::CAST_NONE, kRope);
        PipeBarrier<PIPE_V>();

        // Ensure outQBuf[s] & outKBuf[s] finished previous MTE3 store
        WaitFlag<HardEvent::MTE3_V>(evS);

        // Pass 0: Q heads (nq), Pass 1: K heads (nkv)
        for (uint32_t kind = 0; kind < 2U; ++kind) {
            const uint32_t nh = (kind == 0U) ? nq : nkv;
            const uint32_t el = nh * kD;
            auto srcBf = (kind == 0U) ? inBuf[s][0] : inBuf[s][2U * qEl];
            auto dstBf = (kind == 0U) ? outQBuf[s] : outKBuf[s];
            auto wF = (kind == 0U) ? wQF : wKF;

            Cast(headF, srcBf, RoundMode::CAST_NONE, el);
            PipeBarrier<PIPE_V>();
            Mul(sqF, headF, headF, el);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(redF, sqF, static_cast<int32_t>(nh * 4U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(rmsF, redF, 32, static_cast<int32_t>(nh), 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Muls(rmsF, rmsF, kInvD, nh);
            PipeBarrier<PIPE_V>();
            Adds(rmsF, rmsF, td.eps, nh);
            PipeBarrier<PIPE_V>();
            Sqrt(rmsF, rmsF, nh);
            PipeBarrier<PIPE_V>();
            Div(rmsF, rmsF[16], rmsF, nh);
            PipeBarrier<PIPE_V>();

            uint8_t brcRep = static_cast<uint8_t>((nh + 7U) / 8U);
            uint8_t nh8 = static_cast<uint8_t>(nh);
            Brcb(brcF, rmsF, brcRep, BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            Mul(headF[0],   headF[0],   brcF, 64, nh8, mulScaleRp);
            Mul(headF[64],  headF[64],  brcF, 64, nh8, mulScaleRp);
            Mul(headF[128], headF[128], brcF, 64, nh8, mulScaleRp);
            Mul(headF[192], headF[192], brcF, 64, nh8, mulScaleRp);
            PipeBarrier<PIPE_V>();
            Mul(headF[0],   headF[0],   wF[0],   64, nh8, mulWeightRp);
            Mul(headF[64],  headF[64],  wF[64],  64, nh8, mulWeightRp);
            Mul(headF[128], headF[128], wF[128], 64, nh8, mulWeightRp);
            Mul(headF[192], headF[192], wF[192], 64, nh8, mulWeightRp);
            PipeBarrier<PIPE_V>();

            Mul(tmpA, headF[0],         csF[0],         kHalfRope, nh8, ropeMulRp);
            Mul(tmpB, headF[kHalfRope], csF[kHalfRope], kHalfRope, nh8, ropeMulRp);
            Mul(tmpC, headF[kHalfRope], csF[0],         kHalfRope, nh8, ropeMulRp);
            Mul(tmpD, headF[0],         csF[kHalfRope], kHalfRope, nh8, ropeMulRp);
            PipeBarrier<PIPE_V>();
            Sub(headF[0],         tmpA, tmpB, kHalfRope, nh8, ropeOutRp);
            Add(headF[kHalfRope], tmpC, tmpD, kHalfRope, nh8, ropeOutRp);
            PipeBarrier<PIPE_V>();

            Cast(dstBf, headF, RoundMode::CAST_RINT, el);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(evS);
        SetFlag<HardEvent::V_MTE3>(evS);

        // MTE3: store Q & K
        WaitFlag<HardEvent::V_MTE3>(evS);
        DataCopy(gmQ[static_cast<uint64_t>(r) * qEl],  outQBuf[s], qEl);
        DataCopy(gmK[static_cast<uint64_t>(r) * kvEl], outKBuf[s], kvEl);
        SetFlag<HardEvent::MTE3_V>(evS);
    }

    // Drain remaining events cleanly
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
