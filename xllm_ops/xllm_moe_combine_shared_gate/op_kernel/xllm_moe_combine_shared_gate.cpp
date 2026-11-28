#include "kernel_operator.h"
#include "xllm_moe_combine_shared_gate_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void xllm_moe_combine_shared_gate(
    GM_ADDR g2, GM_ADDR raw_row_ids, GM_ADDR probs,
    GM_ADDR shared_out, GM_ADDR hidden, GM_ADDR gate_w,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmMoeCombineSharedGateTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t T = td.numTokens;
    if (T == 0U) return;
    constexpr uint32_t kH = 2048U;
    constexpr uint32_t kK = 8U;
    constexpr uint32_t kMetaTile = 32U;

    const uint32_t cid = GetBlockIdx();
    const uint32_t nblk = td.blockDim;
    const uint32_t chunksH = td.chunksH;
    const uint32_t hLen = kH / chunksH;
    const uint32_t totalTasks = T * chunksH;
    if (cid >= nblk || cid >= totalTasks) return;

    const uint32_t tasksPer = (totalTasks + nblk - 1U) / nblk;
    const uint32_t taskStart = cid * tasksPer;
    if (taskStart >= totalTasks) return;
    const uint32_t taskEnd = (taskStart + tasksPer < totalTasks) ? (taskStart + tasksPer) : totalTasks;

    const bool hasShared = (td.hasShared != 0U && shared_out != nullptr);
    const bool hasSharedGate = (hasShared && td.hasSharedGate != 0U && hidden != nullptr && gate_w != nullptr);

    TPipe pipe;
    TQue<TPosition::VECIN, 4> qIn;
    TQue<TPosition::VECOUT, 2> qOut;
    TQue<TPosition::VECIN, 2> qMetaI, qMetaP;
    TBuf<TPosition::VECCALC> bAcc, bTmp, bGateW, bWork, bScalar, bProbF, bIdsCache;

    pipe.InitBuffer(qIn, 4, kH * 2U);
    pipe.InitBuffer(qOut, 2, kH * 2U);
    pipe.InitBuffer(qMetaI, 2, kMetaTile * kK * 4U);
    pipe.InitBuffer(qMetaP, 2, kMetaTile * kK * 2U);
    pipe.InitBuffer(bAcc, kH * 4U);
    pipe.InitBuffer(bTmp, kH * 4U);
    pipe.InitBuffer(bGateW, kH * 4U);
    pipe.InitBuffer(bWork, 2048U);
    pipe.InitBuffer(bScalar, 64U);
    pipe.InitBuffer(bProbF, kMetaTile * kK * 4U);
    pipe.InitBuffer(bIdsCache, kMetaTile * kK * 4U);

    GlobalTensor<bfloat16_t> gG2, gSh, gHid, gGW, gOut, gProb;
    GlobalTensor<int32_t> gIds;
    gG2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(g2));
    gIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(raw_row_ids));
    gProb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs));
    if (hasShared) gSh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_out));
    if (hasSharedGate) {
        gHid.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
        gGW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_w));
    }
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

    auto acc = bAcc.Get<float>();
    auto tmp = bTmp.Get<float>();
    auto gateWF = bGateW.Get<float>();
    auto work = bWork.Get<float>();
    auto sc = bScalar.Get<float>();
    auto probF = bProbF.Get<float>();
    auto idsCache = bIdsCache.Get<int32_t>();

    if (hasSharedGate) {
        auto gwLoc = qIn.AllocTensor<bfloat16_t>();
        DataCopy(gwLoc, gGW, kH);
        qIn.EnQue(gwLoc);
        gwLoc = qIn.DeQue<bfloat16_t>();
        Cast(gateWF, gwLoc, RoundMode::CAST_NONE, kH);
        qIn.FreeTensor(gwLoc);
        PipeBarrier<PIPE_V>();
    }

    int32_t cachedT0 = -1000000;
    int32_t cachedNt = 0;

    for (uint32_t task = taskStart; task < taskEnd; ++task) {
        const uint32_t t = task / chunksH;
        const uint32_t hOff = (task % chunksH) * hLen;

        if (static_cast<int32_t>(t) < cachedT0 || static_cast<int32_t>(t) >= cachedT0 + cachedNt) {
            cachedT0 = static_cast<int32_t>(t);
            uint32_t maxTHere = (taskEnd - 1U) / chunksH + 1U;
            uint32_t rem = maxTHere - t;
            cachedNt = static_cast<int32_t>((rem < kMetaTile) ? rem : kMetaTile);
            const uint32_t cnt = static_cast<uint32_t>(cachedNt) * kK;

            auto idLoc = qMetaI.AllocTensor<int32_t>();
            DataCopy(idLoc, gIds[static_cast<uint64_t>(t) * kK], cnt);
            qMetaI.EnQue(idLoc);

            auto prLoc = qMetaP.AllocTensor<bfloat16_t>();
            DataCopyExtParams pp(1, static_cast<uint32_t>(cnt * 2U), 0, 0, 0);
            DataCopyPadExtParams<bfloat16_t> ppad(false, 0, 0, static_cast<bfloat16_t>(0));
            DataCopyPad(prLoc, gProb[static_cast<uint64_t>(t) * kK], pp, ppad);
            qMetaP.EnQue(prLoc);

            idLoc = qMetaI.DeQue<int32_t>();
            prLoc = qMetaP.DeQue<bfloat16_t>();
            SetFlag<HardEvent::S_V>(1);
            WaitFlag<HardEvent::S_V>(1);
            DataCopy(idsCache, idLoc, cnt);
            Cast(probF, prLoc, RoundMode::CAST_NONE, cnt);
            qMetaI.FreeTensor(idLoc);
            qMetaP.FreeTensor(prLoc);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }

        const uint32_t metaOff = (t - static_cast<uint32_t>(cachedT0)) * kK;
        const uint64_t g2Rows = static_cast<uint64_t>(td.g2Rows);
        uint64_t actRows[kK];
        float actWs[kK];
        uint32_t nAct = 0U;
        for (uint32_t k = 0; k < kK; ++k) {
            float w = probF.GetValue(metaOff + k);
            if (w == 0.0f) continue; // EP=2 remote experts have weight==0 -> skip HBM read & OOB-safe!
            int64_t rid64 = static_cast<int64_t>(idsCache.GetValue(metaOff + k));
            if (rid64 < 0) rid64 = -rid64;
            if (static_cast<uint64_t>(rid64) >= g2Rows) continue;
            actRows[nAct] = static_cast<uint64_t>(rid64);
            actWs[nAct] = w;
            ++nAct;
        }

        const uint32_t totalLoads = nAct + (hasSharedGate ? 1U : 0U) + (hasShared ? 1U : 0U);
#define ENQUEUE_LOAD(IDX_EXPR) do { \
            uint32_t _idx = (IDX_EXPR); \
            if (_idx < nAct) { \
                auto _loc = qIn.AllocTensor<bfloat16_t>(); \
                DataCopy(_loc, gG2[actRows[_idx] * kH + hOff], hLen); \
                qIn.EnQue(_loc); \
            } else if (hasSharedGate && _idx == nAct) { \
                auto _loc = qIn.AllocTensor<bfloat16_t>(); \
                DataCopy(_loc, gHid[static_cast<uint64_t>(t) * kH], kH); \
                qIn.EnQue(_loc); \
            } else { \
                auto _loc = qIn.AllocTensor<bfloat16_t>(); \
                DataCopy(_loc, gSh[static_cast<uint64_t>(t) * kH + hOff], hLen); \
                qIn.EnQue(_loc); \
            } \
        } while (0)

        const uint32_t initP = (totalLoads < 4U) ? totalLoads : 4U;
        for (uint32_t p = 0U; p < initP; ++p) {
            ENQUEUE_LOAD(p);
        }
        uint32_t nextLoad = initP;

        if (nAct == 0U) {
            Duplicate(acc, 0.0f, hLen);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t k = 0U; k < nAct; ++k) {
                auto inLoc = qIn.DeQue<bfloat16_t>();
                Cast(tmp, inLoc, RoundMode::CAST_NONE, hLen);
                qIn.FreeTensor(inLoc);
                if (nextLoad < totalLoads) {
                    ENQUEUE_LOAD(nextLoad);
                    ++nextLoad;
                }
                PipeBarrier<PIPE_V>();
                if (k == 0U) Muls(acc, tmp, actWs[0], hLen);
                else         Axpy(acc, tmp, actWs[k], hLen);
                PipeBarrier<PIPE_V>();
            }
        }

        if (hasShared) {
            if (hasSharedGate) {
                auto hidLoc = qIn.DeQue<bfloat16_t>();
                Cast(tmp, hidLoc, RoundMode::CAST_NONE, kH);
                qIn.FreeTensor(hidLoc);
                if (nextLoad < totalLoads) {
                    ENQUEUE_LOAD(nextLoad);
                    ++nextLoad;
                }
                PipeBarrier<PIPE_V>();
                Mul(tmp, tmp, gateWF, kH);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(work, tmp, 64, 32, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sc, work, 32, 1, 1, 1, 1);
                PipeBarrier<PIPE_V>();
                Muls(sc, sc, -1.0f, 8);
                PipeBarrier<PIPE_V>();
                Exp(sc, sc, 8);
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);
                const float gScale = 1.0f / (1.0f + sc.GetValue(0));

                auto shLoc = qIn.DeQue<bfloat16_t>();
                Cast(tmp, shLoc, RoundMode::CAST_NONE, hLen);
                qIn.FreeTensor(shLoc);
                PipeBarrier<PIPE_V>();
                Axpy(acc, tmp, gScale, hLen);
                PipeBarrier<PIPE_V>();
            } else {
                auto shLoc = qIn.DeQue<bfloat16_t>();
                Cast(tmp, shLoc, RoundMode::CAST_NONE, hLen);
                qIn.FreeTensor(shLoc);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, tmp, hLen);
                PipeBarrier<PIPE_V>();
            }
        }

        auto oLoc = qOut.AllocTensor<bfloat16_t>();
        Cast(oLoc, acc, RoundMode::CAST_RINT, hLen);
        qOut.EnQue(oLoc);
        oLoc = qOut.DeQue<bfloat16_t>();
        DataCopy(gOut[static_cast<uint64_t>(t) * kH + hOff], oLoc, hLen);
        qOut.FreeTensor(oLoc);
#undef ENQUEUE_LOAD
    }
}

