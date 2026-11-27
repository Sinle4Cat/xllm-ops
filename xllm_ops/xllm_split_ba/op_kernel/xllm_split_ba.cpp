#include "kernel_operator.h"
#include "xllm_split_ba_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_split_ba(
    GM_ADDR ba, GM_ADDR b, GM_ADDR a,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmSplitBaTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    constexpr uint32_t kTileR = 256U;
    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t rowsPer = (T + nblk - 1U) / nblk;
    const uint32_t rStart = cid * rowsPer;
    if (rStart >= T) return;
    const uint32_t rEnd = (rStart + rowsPer < T) ? (rStart + rowsPer) : T;

    TPipe pipe;
    TQue<TPosition::VECIN, 2> qIn;
    TQue<TPosition::VECOUT, 2> qOutB, qOutA;
    pipe.InitBuffer(qIn, 2, kTileR * 32U * 2U);
    pipe.InitBuffer(qOutB, 2, kTileR * 16U * 2U);
    pipe.InitBuffer(qOutA, 2, kTileR * 16U * 2U);

    GlobalTensor<bfloat16_t> gIn, gB, gA;
    gIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ba));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b));
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));

    for (uint32_t r0 = rStart; r0 < rEnd; r0 += kTileR) {
        const uint32_t nr = (r0 + kTileR <= rEnd) ? kTileR : (rEnd - r0);
        auto inLoc = qIn.AllocTensor<bfloat16_t>();
        DataCopy(inLoc, gIn[static_cast<uint64_t>(r0) * 32U], nr * 32U);
        qIn.EnQue(inLoc);
        inLoc = qIn.DeQue<bfloat16_t>();

        auto bLoc = qOutB.AllocTensor<bfloat16_t>();
        auto aLoc = qOutA.AllocTensor<bfloat16_t>();
        DataCopyParams cp(static_cast<uint16_t>(nr), 1, 1, 0);
        DataCopy(bLoc, inLoc[0], cp);
        DataCopy(aLoc, inLoc[16], cp);
        qIn.FreeTensor(inLoc);
        qOutB.EnQue(bLoc);
        qOutA.EnQue(aLoc);

        bLoc = qOutB.DeQue<bfloat16_t>();
        aLoc = qOutA.DeQue<bfloat16_t>();
        DataCopy(gB[static_cast<uint64_t>(r0) * 16U], bLoc, nr * 16U);
        DataCopy(gA[static_cast<uint64_t>(r0) * 16U], aLoc, nr * 16U);
        qOutB.FreeTensor(bLoc);
        qOutA.FreeTensor(aLoc);
    }
}
