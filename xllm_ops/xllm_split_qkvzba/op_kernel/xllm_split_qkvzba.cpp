#include "kernel_operator.h"
#include "xllm_split_qkvzba_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_split_qkvzba(
    GM_ADDR fused, GM_ADDR qkv, GM_ADDR z, GM_ADDR b, GM_ADDR a,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmSplitQkvzbaTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    constexpr uint32_t kQKV = 4096U;
    constexpr uint32_t kZ   = 2048U;
    constexpr uint32_t kBA  = 16U;
    constexpr uint32_t kUsed = kQKV + kZ + kBA + kBA; // 6176 bf16 = 12352 B (mult of 32B)

    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t rowsPer = (T + nblk - 1U) / nblk;
    const uint32_t rStart = cid * rowsPer;
    if (rStart >= T) return;
    const uint32_t rEnd = (rStart + rowsPer < T) ? (rStart + rowsPer) : T;
    const uint64_t stride = td.strideCols;

    TPipe pipe;
    TBuf<TPosition::VECCALC> bBuf0, bBuf1;
    pipe.InitBuffer(bBuf0, kUsed * 2U);
    pipe.InitBuffer(bBuf1, kUsed * 2U);

    GlobalTensor<bfloat16_t> gIn, gQKV, gZ, gB, gA;
    gIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fused));
    gQKV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
    gZ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(z));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b));
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));

    LocalTensor<bfloat16_t> bufs[2] = {bBuf0.Get<bfloat16_t>(), bBuf1.Get<bfloat16_t>()};
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);

    // Prologue: prefetch row rStart into slot 0
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    DataCopy(bufs[0], gIn[static_cast<uint64_t>(rStart) * stride], kUsed);
    SetFlag<HardEvent::MTE2_MTE3>(0);

    // True overlapped 2-stage DMA pipeline: prefetch r+1 into (1-s) BEFORE storing s!
    for (uint32_t r = rStart; r < rEnd; ++r) {
        const uint32_t s = (r - rStart) & 1U;
        const int32_t evS = static_cast<int32_t>(s);
        if (r + 1U < rEnd) {
            const uint32_t ns = 1U - s;
            const int32_t evN = static_cast<int32_t>(ns);
            WaitFlag<HardEvent::MTE3_MTE2>(evN);
            DataCopy(bufs[ns], gIn[static_cast<uint64_t>(r + 1U) * stride], kUsed);
            SetFlag<HardEvent::MTE2_MTE3>(evN);
        }
        WaitFlag<HardEvent::MTE2_MTE3>(evS);
        DataCopy(gQKV[static_cast<uint64_t>(r) * kQKV], bufs[s][0], kQKV);
        DataCopy(gZ[static_cast<uint64_t>(r) * kZ],     bufs[s][kQKV], kZ);
        DataCopy(gB[static_cast<uint64_t>(r) * kBA],    bufs[s][kQKV + kZ], kBA);
        DataCopy(gA[static_cast<uint64_t>(r) * kBA],    bufs[s][kQKV + kZ + kBA], kBA);
        SetFlag<HardEvent::MTE3_MTE2>(evS);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
}
