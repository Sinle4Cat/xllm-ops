#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "xllm_fused_moe_decode_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kNumExpertsEp1 = 256U;
constexpr uint32_t kNumExpertsEp2 = 128U;
constexpr uint32_t kH             = 2048U;
constexpr uint32_t kInterEp1      = 256U;
constexpr uint32_t kW13NEp1       = 512U;
constexpr uint32_t kInterEp2      = 512U;
constexpr uint32_t kW13NEp2       = 1024U;
constexpr uint32_t kTopK          = 8U;
constexpr uint32_t kMaxT          = 128U;
constexpr uint32_t kMaxM          = kMaxT * kTopK;   // 1024
constexpr uint32_t kMaxMTilesEp1  = 384U;            // >= kNumExpertsEp1 + kMaxM / 16 (320)
constexpr uint32_t kMaxMTilesEp2  = 256U;            // >= kNumExpertsEp2 + kMaxM / 16 (192)
constexpr uint32_t kMPad          = 16U;
constexpr uint32_t kKSub          = 128U;
constexpr uint32_t kBSlotElems    = 65536U;          // 128 KB in BF16
constexpr uint32_t kA1SlotElems   = kMPad * kH;      // 64 KB in BF16 (double-buffered aL1 -> 128KB total)
constexpr uint32_t kA0SlotStr     = 2048U;           // 4 KB in BF16 (fractals 0..7 vs 8..15 -> disjoint L0A SRAM banks on C220)
constexpr uint32_t kB0SlotStr     = 16384U;          // 32 KB in BF16 (physical L0B Bank 0 / Bank 1)
constexpr uint32_t kC0SlotStr     = 16384U;          // 64 KB in FP32 (physical L0C Bank 0 / Bank 1)

constexpr int32_t EV_BL1_0 = 0;
constexpr int32_t EV_BL1_1 = 1;
constexpr int32_t EV_AL1_0 = 2;
constexpr int32_t EV_AL1_1 = 3;
constexpr int32_t EV_L0_0  = 4;
constexpr int32_t EV_L0_1  = 5;
constexpr int32_t EV_CL0_0 = 0;
constexpr int32_t EV_CL0_1 = 1;

__aicore__ inline void PrefetchICache8()
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2201) || (__NPU_ARCH__ == 3510))
    AscendC::ICachePreLoad(8);
#endif
}

__aicore__ inline void PreloadIdsToDCache(GM_ADDR topk_ids, uint32_t numElems)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2201) || (__NPU_ARCH__ == 3510))
    GlobalTensor<uint64_t> idsU64;
    idsU64.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(topk_ids));
    const int64_t totalBytes = static_cast<int64_t>(numElems) * static_cast<int64_t>(sizeof(int32_t));
    for (int64_t off = 0; off < totalBytes; off += 256) {
        DataCachePreload(idsU64, off);
    }
#else
    (void)topk_ids;
    (void)numElems;
#endif
}

// ============================================================================
// Template 1: EP=1 (E=256, kInter=256, kW13N=512, FRACTAL_NZ_NN weights)
// ============================================================================
class XllmFusedMoeDecodeKernelEp1 {
public:
    __aicore__ inline XllmFusedMoeDecodeKernelEp1() {}

    __aicore__ inline void Init(
        GM_ADDR hidden_states, GM_ADDR topk_ids, GM_ADDR topk_weights,
        GM_ADDR w13, GM_ADDR w2, GM_ADDR shared_out, GM_ADDR shared_gate_w,
        GM_ADDR out, GM_ADDR workspace, const XllmFusedMoeDecodeTilingData& td)
    {
        td_ = td;
        T_ = td.numTokens;
        M_ = T_ * kTopK;
        hasShared_ = (td.hasShared != 0U && shared_out != nullptr);
        hasSharedGate_ = (hasShared_ && td.hasSharedGate != 0U && shared_gate_w != nullptr);

        if ASCEND_IS_AIC {
            cid_ = GetBlockIdx();
            PreloadIdsToDCache(topk_ids, M_);
        } else {
            aivIdx_ = GetBlockIdx();
            cid_ = aivIdx_ >> 1;
        }

        hidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_states));
        idsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids));
        wgtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(topk_weights));
        w13Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w13));
        w2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2));
        // Bypass L2 for one-shot streaming expert weights so activations & workspace stay L2-resident.
        w13Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        w2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (hasShared_)     shGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_out));
        if (hasSharedGate_) gwGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_w));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        GM_ADDR ws = GetUserWorkspace(workspace);
        wsG1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + td.offWsG1));
        wsActGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws + td.offWsAct));
        wsG2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + td.offWsG2));

        if ASCEND_IS_AIC {
            pipe_.InitBuffer(aL1Buf_, 2U * kA1SlotElems * sizeof(bfloat16_t));
            pipe_.InitBuffer(bL1Buf_, 2U * kBSlotElems * sizeof(bfloat16_t));
            pipe_.InitBuffer(aL0Buf_, 2U * kA0SlotStr * sizeof(bfloat16_t));
            pipe_.InitBuffer(bL0Buf_, 2U * kB0SlotStr * sizeof(bfloat16_t));
            pipe_.InitBuffer(cL0Buf_, 2U * kC0SlotStr * sizeof(float));
            aL1_ = aL1Buf_.Get<bfloat16_t>();
            bL1_ = bL1Buf_.Get<bfloat16_t>();
            aL0_ = aL0Buf_.Get<bfloat16_t>();
            bL0_ = bL0Buf_.Get<bfloat16_t>();
            cL0_ = cL0Buf_.Get<float>();
        }
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(uAccBuf_,    kH * sizeof(float));
            pipe_.InitBuffer(uTmp0Buf_,   kH * sizeof(float));
            pipe_.InitBuffer(uTmp1Buf_,   kH * sizeof(float));
            pipe_.InitBuffer(uGateWBuf_,  kH * sizeof(float));
            pipe_.InitBuffer(uBf0Buf_,    kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uBf1Buf_,    kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uOutBfBuf_,  2U * kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uWorkBuf_,   512U * sizeof(float));
            pipe_.InitBuffer(uProbBfBuf_, kMaxM * sizeof(bfloat16_t));
            pipe_.InitBuffer(uProbFBuf_,  kMaxM * sizeof(float));
            uAcc_    = uAccBuf_.Get<float>();
            uTmp0_   = uTmp0Buf_.Get<float>();
            uTmp1_   = uTmp1Buf_.Get<float>();
            uGateW_  = uGateWBuf_.Get<float>();
            uBf0_    = uBf0Buf_.Get<bfloat16_t>();
            uBf1_    = uBf1Buf_.Get<bfloat16_t>();
            uOutBf_  = uOutBfBuf_.Get<bfloat16_t>();
            uWork_   = uWorkBuf_.Get<float>();
            uProbBf_ = uProbBfBuf_.Get<bfloat16_t>();
            uProbF_  = uProbFBuf_.Get<float>();
        }

        BuildActiveExperts();
    }

    __aicore__ inline void Process()
    {
        PipeBarrier<PIPE_ALL>();
        if ASCEND_IS_AIC { RunStage1Aic(); }
        SyncAll<false>();
        if ASCEND_IS_AIV { RunStage15SwiGluAiv(); }
        SyncAll<false>();
        if ASCEND_IS_AIC { RunStage2Aic(); }
        SyncAll<false>();
        if ASCEND_IS_AIV { RunStage3CombineAiv(); }
    }

private:
    __aicore__ inline void BuildActiveExperts()
    {
        if ASCEND_IS_AIV {
            // Bulk MTE2 load of topk_ids into UB (M_ = T_*8 -> M_*4B = T_*32B, always 32B-aligned).
            auto uIds = uTmp0_.ReinterpretCast<int32_t>();
            DataCopy(uIds, idsGm_, M_);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            if (T_ == 1U) {
                uint16_t eids[kTopK];
                bool allDistinct = true;
                for (uint32_t k = 0; k < kTopK; ++k) {
                    int32_t e = uIds.GetValue(k);
                    if (e < 0 || e >= static_cast<int32_t>(kNumExpertsEp1)) e = 0;
                    eids[k] = static_cast<uint16_t>(e);
                    for (uint32_t j = 0; j < k; ++j) {
                        if (eids[j] == eids[k]) allDistinct = false;
                    }
                }
                if (allDistinct) {
                    nAct_ = kTopK;
                    nMTiles_ = kTopK;
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        actExpId_[k]     = eids[k];
                        actExpOff_[k]    = static_cast<uint16_t>(k);
                        actExpCnt_[k]    = 1U;
                        sortedTok_[k]    = 0U;
                        origToSorted_[k] = static_cast<uint16_t>(k);
                        mtExpU_[k]       = static_cast<uint16_t>(k);
                        mtM0_[k]         = 0U;
                        mtMc_[k]         = 1U;
                    }
                    SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
                    SetFlag<HardEvent::S_V>(0);    WaitFlag<HardEvent::S_V>(0);
                    return;
                }
            }
            uint16_t counts[kNumExpertsEp1];
            uint16_t writePos[kNumExpertsEp1];
            uint16_t eids[kMaxM];
            for (uint32_t e = 0; e < kNumExpertsEp1; ++e) counts[e] = 0U;
            for (uint32_t idx = 0; idx < M_; ++idx) {
                int32_t e = uIds.GetValue(idx);
                if (e < 0 || e >= static_cast<int32_t>(kNumExpertsEp1)) e = 0;
                uint16_t eu = static_cast<uint16_t>(e);
                eids[idx] = eu;
                counts[eu] = static_cast<uint16_t>(counts[eu] + 1U);
            }
            SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
            SetFlag<HardEvent::S_V>(0);    WaitFlag<HardEvent::S_V>(0);
            uint32_t nAct = 0U, off = 0U, nMT = 0U;
            for (uint32_t e = 0; e < kNumExpertsEp1; ++e) {
                uint16_t c = counts[e];
                if (c > 0U) {
                    actExpId_[nAct]  = static_cast<uint16_t>(e);
                    actExpOff_[nAct] = static_cast<uint16_t>(off);
                    actExpCnt_[nAct] = c;
                    writePos[e]      = static_cast<uint16_t>(off);
                    for (uint32_t m0 = 0U; m0 < c; m0 += kMPad) {
                        uint32_t rem = c - m0;
                        mtExpU_[nMT] = static_cast<uint16_t>(nAct);
                        mtM0_[nMT]   = static_cast<uint16_t>(m0);
                        mtMc_[nMT]   = static_cast<uint8_t>(rem < kMPad ? rem : kMPad);
                        ++nMT;
                    }
                    off += c;
                    ++nAct;
                }
            }
            nAct_ = nAct;
            nMTiles_ = nMT;
            for (uint32_t idx = 0; idx < M_; ++idx) {
                uint16_t pos = writePos[eids[idx]];
                writePos[eids[idx]] = static_cast<uint16_t>(pos + 1U);
                sortedTok_[pos]    = static_cast<uint8_t>(idx >> 3);
                origToSorted_[idx] = pos;
            }
            return;
        }
        if (T_ == 1U) {
            uint16_t eids[kTopK];
            bool allDistinct = true;
            for (uint32_t k = 0; k < kTopK; ++k) {
                int32_t e = idsGm_.GetValue(k);
                if (e < 0 || e >= static_cast<int32_t>(kNumExpertsEp1)) e = 0;
                eids[k] = static_cast<uint16_t>(e);
                for (uint32_t j = 0; j < k; ++j) {
                    if (eids[j] == eids[k]) allDistinct = false;
                }
            }
            if (allDistinct) {
                nAct_ = kTopK;
                nMTiles_ = kTopK;
                for (uint32_t k = 0; k < kTopK; ++k) {
                    actExpId_[k]     = eids[k];
                    actExpOff_[k]    = static_cast<uint16_t>(k);
                    actExpCnt_[k]    = 1U;
                    sortedTok_[k]    = 0U;
                    origToSorted_[k] = static_cast<uint16_t>(k);
                    mtExpU_[k]       = static_cast<uint16_t>(k);
                    mtM0_[k]         = 0U;
                    mtMc_[k]         = 1U;
                }
                return;
            }
        }
        uint16_t counts[kNumExpertsEp1];
        uint16_t writePos[kNumExpertsEp1];
        uint16_t eids[kMaxM];
        for (uint32_t e = 0; e < kNumExpertsEp1; ++e) counts[e] = 0U;
        for (uint32_t idx = 0; idx < M_; ++idx) {
            int32_t e = idsGm_.GetValue(idx);
            if (e < 0 || e >= static_cast<int32_t>(kNumExpertsEp1)) e = 0;
            uint16_t eu = static_cast<uint16_t>(e);
            eids[idx] = eu;
            counts[eu] = static_cast<uint16_t>(counts[eu] + 1U);
        }
        uint32_t nAct = 0U, off = 0U, nMT = 0U;
        for (uint32_t e = 0; e < kNumExpertsEp1; ++e) {
            uint16_t c = counts[e];
            if (c > 0U) {
                actExpId_[nAct]  = static_cast<uint16_t>(e);
                actExpOff_[nAct] = static_cast<uint16_t>(off);
                actExpCnt_[nAct] = c;
                writePos[e]      = static_cast<uint16_t>(off);
                for (uint32_t m0 = 0U; m0 < c; m0 += kMPad) {
                    uint32_t rem = c - m0;
                    mtExpU_[nMT] = static_cast<uint16_t>(nAct);
                    mtM0_[nMT]   = static_cast<uint16_t>(m0);
                    mtMc_[nMT]   = static_cast<uint8_t>(rem < kMPad ? rem : kMPad);
                    ++nMT;
                }
                off += c;
                ++nAct;
            }
        }
        nAct_ = nAct;
        nMTiles_ = nMT;
        for (uint32_t idx = 0; idx < M_; ++idx) {
            uint16_t pos = writePos[eids[idx]];
            writePos[eids[idx]] = static_cast<uint16_t>(pos + 1U);
            sortedTok_[pos]    = static_cast<uint16_t>(idx >> 3);
            origToSorted_[idx] = pos;
        }
    }

    __aicore__ inline void CopyGmNdToL1Nz(
        const LocalTensor<bfloat16_t>& dstL1,
        const GlobalTensor<bfloat16_t>& srcGm,
        uint32_t rowsAct, uint32_t rowsAlign, uint32_t cols)
    {
        Nd2NzParams p;
        p.ndNum = 1; p.nValue = rowsAct; p.dValue = cols; p.srcDValue = cols;
        p.dstNzC0Stride = rowsAlign; p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
        DataCopy(dstL1, srcGm, p);
    }

    __aicore__ inline void LoadA16x128(
        const LocalTensor<bfloat16_t>& dstL0A,
        const LocalTensor<bfloat16_t>& srcAL1, uint32_t k0Blk)
    {
        LoadData2DParams p;
        p.startIndex = static_cast<uint16_t>(k0Blk);
        p.repeatTimes = 8; p.srcStride = 1; p.dstGap = 0; p.ifTranspose = false;
        PipeBarrier<PIPE_MTE1>();
        LoadData(dstL0A, srcAL1, p);
        PipeBarrier<PIPE_MTE1>();
    }

    __aicore__ inline void LoadB128xN(
        const LocalTensor<bfloat16_t>& dstL0B,
        const LocalTensor<bfloat16_t>& srcBL1,
        uint32_t kStart, uint32_t kLoad, uint32_t nSub)
    {
        LoadData3DParamsV2<bfloat16_t> p;
        p.l1H = static_cast<uint16_t>(kLoad / 16U);
        p.l1W = 16; p.padList[0] = 0; p.padList[1] = 0; p.padList[2] = 0; p.padList[3] = 0;
        p.kExtension = static_cast<uint16_t>(nSub);
        p.mExtension = static_cast<uint16_t>(kKSub);
        p.kStartPt = 0; p.mStartPt = static_cast<uint16_t>(kStart);
        p.strideW = 1; p.strideH = 1; p.filterW = 1; p.filterH = 1;
        p.dilationFilterW = 1; p.dilationFilterH = 1;
        p.enTranspose = 1; p.fMatrixCtrl = 0;
        p.channelSize = static_cast<uint16_t>(nSub);
        // Serialize LoadData2D(L0A) vs LoadData3D(L0B) on MTE1 to avoid L0A MTE conflict on dav_c220.
        PipeBarrier<PIPE_MTE1>();
        LoadData(dstL0B, srcBL1, p);
        PipeBarrier<PIPE_MTE1>();
    }

    __aicore__ inline void PrefetchW13Contig128KB(
        const LocalTensor<bfloat16_t>& dstBL1, uint32_t expId, uint32_t ic)
    {
        const uint64_t base = static_cast<uint64_t>(expId) * (kH * kW13NEp1) +
                              static_cast<uint64_t>(ic) * (32ULL * kH);
        DataCopy(dstBL1, w13Gm_[base], 32U * kH);
    }

    __aicore__ inline void PrefetchW2Tile(
        const LocalTensor<bfloat16_t>& dstBL1, uint32_t expId, uint32_t nb, uint32_t nSub)
    {
        const uint64_t base = static_cast<uint64_t>(expId) * (kInterEp1 * kH) +
                              static_cast<uint64_t>(nb) * (static_cast<uint64_t>(nSub) * kInterEp1);
        DataCopy(dstBL1, w2Gm_[base], nSub * kInterEp1);
    }

    __aicore__ inline void LoadAForStage1(const LocalTensor<bfloat16_t>& dstAL1, uint32_t mt)
    {
        const uint32_t u = mtExpU_[mt];
        const uint32_t off = actExpOff_[u] + mtM0_[mt];
        const uint32_t mc = mtMc_[mt];
        for (uint32_t r = 0; r < mc; ++r) {
            const uint32_t tok = sortedTok_[off + r];
            CopyGmNdToL1Nz(dstAL1[r * 16U], hidGm_[static_cast<uint64_t>(tok) * kH], 1U, kMPad, kH);
        }
    }

    __aicore__ inline void RunStage1Aic()
    {
        constexpr uint32_t kN1Sub = 32U;
        constexpr uint32_t kN1Chunks = kW13NEp1 / kN1Sub;
        constexpr uint32_t kSubPer = kH / kKSub;
        const uint32_t totalTasks = nMTiles_ * kN1Chunks;
        const uint32_t base = totalTasks / td_.numAic;
        const uint32_t rem  = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);

        const bool singleTokReuse = (T_ == 1U && nAct_ == kTopK);
        {
            const uint32_t mt0 = tStart >> 4;
            const uint32_t ic0 = tStart & 15U;
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            if (singleTokReuse) CopyGmNdToL1Nz(aL1_[0], hidGm_[0], 1U, kMPad, kH);
            else LoadAForStage1(aL1_[0], mt0);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW13Contig128KB(bL1_[0], actExpId_[mtExpU_[mt0]], ic0);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }
        uint32_t aSlot = 0U, cSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t bSlot = ti & 1U;
            const int32_t evB = (bSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const uint32_t task = tStart + ti;
            const uint32_t mt = task >> 4;
            const uint32_t ic = task & 15U;
            const uint32_t u = mtExpU_[mt];
            const uint32_t off = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc = mtMc_[mt];
            const bool firstOfMt = (ti == 0U) || (!singleTokReuse && mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (!singleTokReuse && ((task + 1U) >> 4) != mt);
            prevMt = mt;
            if (ti + 1U < tCnt) {
                const uint32_t nbSlot = 1U - bSlot;
                const int32_t evNB = (nbSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
                const uint32_t nTask = task + 1U;
                const uint32_t nMt = nTask >> 4;
                const uint32_t nIc = nTask & 15U;
                WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                PrefetchW13Contig128KB(bL1_[nbSlot * kBSlotElems], actExpId_[mtExpU_[nMt]], nIc);
                SetFlag<HardEvent::MTE2_MTE1>(evNB);
                if (!singleTokReuse && nMt != mt) {
                    const uint32_t naSlot = 1U - aSlot;
                    const int32_t evNA = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                    WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                    LoadAForStage1(aL1_[naSlot * kA1SlotElems], nMt);
                    SetFlag<HardEvent::MTE2_MTE1>(evNA);
                }
            }
            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::MTE2_MTE1>(evB);
            const auto curAL1 = aL1_[aSlot * kA1SlotElems];
            const auto curBL1 = bL1_[bSlot * kBSlotElems];
            const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;
            const auto curCL0 = cL0_[cSlot * kC0SlotStr];
            WaitFlag<HardEvent::FIX_M>(evC);
            // EP1 Stage1 (M=16, N=32 -> M_blk*N_blk=2): pair-wise 2-slot L0 ping-pong avoids
            // narrow-N Mmad/MTE1 L0 conflict on dav_c220 while overlapping slot-1 load with slot-0 Mmad.
            for (uint32_t ks = 0U; ks < kSubPer; ks += 2U) {
                LoadA16x128(aL0_[0], curAL1, ks * 8U);
                LoadB128xN(bL0_[0], curBL1, ks * kKSub, kH, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                LoadA16x128(aL0_[kA0SlotStr], curAL1, (ks + 1U) * 8U);
                LoadB128xN(bL0_[kB0SlotStr], curBL1, (ks + 1U) * kKSub, kH, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                PipeBarrier<PIPE_M>();
                MmadParams mp0; mp0.m = kMPad; mp0.n = kN1Sub; mp0.k = kKSub;
                mp0.cmatrixInitVal = (ks == 0U); mp0.cmatrixSource = false;
                Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                PipeBarrier<PIPE_M>();
                WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                MmadParams mp1; mp1.m = kMPad; mp1.n = kN1Sub; mp1.k = kKSub;
                mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_0);
                WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                PipeBarrier<PIPE_MTE1>();
            }
            SetFlag<HardEvent::MTE1_MTE2>(evB);
            if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);
            SetFlag<HardEvent::M_FIX>(evC);
            WaitFlag<HardEvent::M_FIX>(evC);
            FixpipeParamsV220 fp;
            fp.nSize = kN1Sub; fp.mSize = static_cast<uint16_t>(mc);
            fp.srcStride = kMPad; fp.dstStride = kW13NEp1; fp.ndNum = 1U;
            Fixpipe(wsG1Gm_[static_cast<uint64_t>(off) * kW13NEp1 + ic * kN1Sub],
                    curCL0, fp);
            SetFlag<HardEvent::FIX_M>(evC);
            SetFlag<HardEvent::FIX_MTE1>(evC);
            WaitFlag<HardEvent::FIX_MTE1>(evC);
            cSlot ^= 1U;
            if (!singleTokReuse && lastOfMt) aSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage15SwiGluAiv()
    {
        const uint32_t nAiv = td_.numAic * 2U;
        const uint32_t base = M_ / nAiv;
        const uint32_t rem  = M_ % nAiv;
        const uint32_t rStart = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        const uint32_t rCnt   = base + (aivIdx_ < rem ? 1U : 0U);
        if (rCnt == 0U) return;
        constexpr uint32_t kBatchR = 4U;
        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        uint32_t outSlot = 0U;
        for (uint32_t r0 = rStart; r0 < rStart + rCnt; r0 += kBatchR) {
            const uint32_t nr = (r0 + kBatchR <= rStart + rCnt) ? kBatchR : (rStart + rCnt - r0);
            DataCopy(uTmp0_, wsG1Gm_[static_cast<uint64_t>(r0) * kW13NEp1], nr * kW13NEp1);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            for (uint32_t i = 0; i < nr; ++i) {
                DataCopy(uAcc_[i * kInterEp1],  uTmp0_[i * kW13NEp1],             kInterEp1);
                DataCopy(uTmp1_[i * kInterEp1], uTmp0_[i * kW13NEp1 + kInterEp1], kInterEp1);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t nElems = nr * kInterEp1;
            Muls(uTmp0_, uAcc_, -1.0f, nElems); PipeBarrier<PIPE_V>();
            Exp(uTmp0_, uTmp0_, nElems);        PipeBarrier<PIPE_V>();
            Adds(uTmp0_, uTmp0_, 1.0f, nElems); PipeBarrier<PIPE_V>();
            Div(uAcc_, uAcc_, uTmp0_, nElems);  PipeBarrier<PIPE_V>();
            Mul(uAcc_, uAcc_, uTmp1_, nElems);  PipeBarrier<PIPE_V>();
            const int32_t evOut = static_cast<int32_t>(outSlot);
            auto curOut = uOutBf_[outSlot * kH];
            WaitFlag<HardEvent::MTE3_V>(evOut);
            Cast(curOut, uAcc_, RoundMode::CAST_RINT, nElems);
            SetFlag<HardEvent::V_MTE3>(evOut); WaitFlag<HardEvent::V_MTE3>(evOut);
            DataCopy(wsActGm_[static_cast<uint64_t>(r0) * kInterEp1], curOut, nElems);
            SetFlag<HardEvent::MTE3_V>(evOut);
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
            outSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage2Aic()
    {
        const bool use256 = (nMTiles_ > td_.numAic);
        const uint32_t n2Sub = use256 ? 256U : 128U;
        const uint32_t n2Shift = use256 ? 3U : 4U;
        const uint32_t n2Mask = (1U << n2Shift) - 1U;
        const uint32_t n2Chunks = 1U << n2Shift;
        constexpr uint32_t kA1S2Str = kMPad * kInterEp1;
        const uint32_t totalTasks = nMTiles_ * n2Chunks;
        const uint32_t base = totalTasks / td_.numAic;
        const uint32_t rem  = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);
        {
            const uint32_t mt0 = tStart >> n2Shift;
            const uint32_t nb0 = tStart & n2Mask;
            const uint32_t u0  = mtExpU_[mt0];
            const uint32_t off0 = actExpOff_[u0] + mtM0_[mt0];
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            CopyGmNdToL1Nz(aL1_[0], wsActGm_[static_cast<uint64_t>(off0) * kInterEp1],
                           mtMc_[mt0], kMPad, kInterEp1);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW2Tile(bL1_[0], actExpId_[u0], nb0, n2Sub);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }
        uint32_t aSlot = 0U, cSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t bSlot = ti & 1U;
            const int32_t evB = (bSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const uint32_t task = tStart + ti;
            const uint32_t mt = task >> n2Shift;
            const uint32_t nb = task & n2Mask;
            const uint32_t u = mtExpU_[mt];
            const uint32_t off = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc = mtMc_[mt];
            const bool firstOfMt = (ti == 0U) || (mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (((task + 1U) >> n2Shift) != mt);
            prevMt = mt;
            if (ti + 1U < tCnt) {
                const uint32_t nbSlot = 1U - bSlot;
                const int32_t evNB = (nbSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
                const uint32_t nTask = task + 1U;
                const uint32_t nMt = nTask >> n2Shift;
                const uint32_t nNb = nTask & n2Mask;
                const uint32_t nU  = mtExpU_[nMt];
                WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                PrefetchW2Tile(bL1_[nbSlot * kBSlotElems], actExpId_[nU], nNb, n2Sub);
                SetFlag<HardEvent::MTE2_MTE1>(evNB);
                if (nMt != mt) {
                    const uint32_t naSlot = 1U - aSlot;
                    const int32_t evNA = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                    const uint32_t nOff = actExpOff_[nU] + mtM0_[nMt];
                    WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                    CopyGmNdToL1Nz(aL1_[naSlot * kA1S2Str],
                                   wsActGm_[static_cast<uint64_t>(nOff) * kInterEp1],
                                   mtMc_[nMt], kMPad, kInterEp1);
                    SetFlag<HardEvent::MTE2_MTE1>(evNA);
                }
            }
            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::MTE2_MTE1>(evB);
            const auto curAL1 = aL1_[aSlot * kA1S2Str];
            const auto curBL1 = bL1_[bSlot * kBSlotElems];
            const uint32_t nHalves = use256 ? 2U : 1U;
            for (uint32_t h = 0U; h < nHalves; ++h) {
                const auto subBL1 = curBL1[h * (128U * kInterEp1)];
                const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;
                const auto curCL0 = cL0_[cSlot * kC0SlotStr];
                WaitFlag<HardEvent::FIX_M>(evC);

                LoadA16x128(aL0_[0], curAL1, 0U);
                LoadB128xN(bL0_[0], subBL1, 0U, kInterEp1, 128U);
                SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                LoadA16x128(aL0_[kA0SlotStr], curAL1, 8U);
                LoadB128xN(bL0_[kB0SlotStr], subBL1, kKSub, kInterEp1, 128U);
                SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                PipeBarrier<PIPE_M>();
                MmadParams mp0; mp0.m = kMPad; mp0.n = 128U; mp0.k = kKSub;
                mp0.cmatrixInitVal = true; mp0.cmatrixSource = false;
                Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                PipeBarrier<PIPE_M>();
                WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                MmadParams mp1; mp1.m = kMPad; mp1.n = 128U; mp1.k = kKSub;
                mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_0);
                WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                PipeBarrier<PIPE_MTE1>();

                if (h + 1U == nHalves) {
                    SetFlag<HardEvent::MTE1_MTE2>(evB);
                    if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);
                }
                SetFlag<HardEvent::M_FIX>(evC);
                WaitFlag<HardEvent::M_FIX>(evC);
                FixpipeParamsV220 fp;
                fp.nSize = 128U; fp.mSize = static_cast<uint16_t>(mc);
                fp.srcStride = kMPad; fp.dstStride = kH; fp.ndNum = 1U;
                Fixpipe(wsG2Gm_[static_cast<uint64_t>(off) * kH + nb * n2Sub + h * 128U],
                        curCL0, fp);
                SetFlag<HardEvent::FIX_M>(evC);
                SetFlag<HardEvent::FIX_MTE1>(evC);
                WaitFlag<HardEvent::FIX_MTE1>(evC);
                cSlot ^= 1U;
            }
            if (lastOfMt) aSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage3CombineAiv()
    {
        const uint32_t nAiv = td_.numAic * 2U;
        const uint32_t chunksH = td_.chunksH;
        const uint32_t hLen = kH / chunksH;
        const uint32_t totalTasks = T_ * chunksH;
        if (aivIdx_ >= totalTasks) return;
        const uint32_t base = totalTasks / nAiv;
        const uint32_t rem  = totalTasks % nAiv;
        const uint32_t taskStart = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        const uint32_t taskCnt   = base + (aivIdx_ < rem ? 1U : 0U);
        if (taskCnt == 0U) return;

        const uint32_t mAlign = (M_ + 15U) & ~15U;
        DataCopyExtParams wgtCp(1U, M_ * sizeof(bfloat16_t), 0U, 0U, 0U);
        DataCopyPadExtParams<bfloat16_t> wgtPad(true, 0U, static_cast<uint8_t>(mAlign - M_), static_cast<bfloat16_t>(0));
        DataCopyPad(uProbBf_, wgtGm_, wgtCp, wgtPad);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        Cast(uProbF_, uProbBf_, RoundMode::CAST_NONE, mAlign);
        PipeBarrier<PIPE_V>();
        if (hasSharedGate_) {
            DataCopy(uBf0_, gwGm_, kH);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            Cast(uGateW_, uBf0_, RoundMode::CAST_NONE, kH);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);

        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        uint32_t outSlot = 0U;
        uint32_t cachedGateTok = 0xFFFFFFFFU;
        float cachedGScale = 1.0f;
        for (uint32_t ti = 0U; ti < taskCnt; ++ti) {
            const uint32_t task = taskStart + ti;
            const uint32_t t = task / chunksH;
            const uint32_t hOff = (task % chunksH) * hLen;
            if (hasSharedGate_ && t != cachedGateTok) {
                SetFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(3);
                DataCopy(uBf0_, hidGm_[static_cast<uint64_t>(t) * kH], kH);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                Cast(uTmp0_, uBf0_, RoundMode::CAST_NONE, kH);
                PipeBarrier<PIPE_V>();
                Mul(uTmp0_, uTmp0_, uGateW_, kH);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(uWork_[64], uTmp0_, uWork_, kH);
                PipeBarrier<PIPE_V>();
                Muls(uWork_[64], uWork_[64], -1.0f, 8);
                PipeBarrier<PIPE_V>();
                Exp(uWork_[64], uWork_[64], 8);
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                cachedGScale = 1.0f / (1.0f + uWork_.GetValue(64));
                cachedGateTok = t;
            }
            uint64_t rows[kTopK];
            float ws[kTopK];
            for (uint32_t k = 0; k < kTopK; ++k) {
                rows[k] = static_cast<uint64_t>(origToSorted_[t * kTopK + k]);
                ws[k]   = uProbF_.GetValue(t * kTopK + k);
            }
            SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(0);
            DataCopy(uTmp0_, wsG2Gm_[rows[0] * kH + hOff], hLen);
            SetFlag<HardEvent::MTE2_V>(0);
            for (uint32_t k = 0; k < kTopK; ++k) {
                const uint32_t s = k & 1U;
                const int32_t evS = static_cast<int32_t>(s);
                if (k + 1U < kTopK) {
                    const uint32_t ns = 1U - s;
                    const int32_t evN = static_cast<int32_t>(ns);
                    WaitFlag<HardEvent::V_MTE2>(evN);
                    DataCopy((ns == 0U) ? uTmp0_ : uTmp1_, wsG2Gm_[rows[k + 1U] * kH + hOff], hLen);
                    SetFlag<HardEvent::MTE2_V>(evN);
                } else if (hasShared_) {
                    DataCopy(uBf1_, shGm_[static_cast<uint64_t>(t) * kH + hOff], hLen);
                    SetFlag<HardEvent::MTE2_V>(2);
                }
                WaitFlag<HardEvent::MTE2_V>(evS);
                auto cur = (s == 0U) ? uTmp0_ : uTmp1_;
                if (k == 0U) Muls(uAcc_, cur, ws[0], hLen);
                else         Axpy(uAcc_, cur, ws[k], hLen);
                SetFlag<HardEvent::V_MTE2>(evS);
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
            if (hasShared_) {
                WaitFlag<HardEvent::MTE2_V>(2);
                Cast(uTmp0_, uBf1_, RoundMode::CAST_NONE, hLen);
                SetFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(2);
                PipeBarrier<PIPE_V>();
                if (hasSharedGate_) Axpy(uAcc_, uTmp0_, cachedGScale, hLen);
                else                Add(uAcc_, uAcc_, uTmp0_, hLen);
                PipeBarrier<PIPE_V>();
            }
            const int32_t evOut = static_cast<int32_t>(outSlot);
            auto curOut = uOutBf_[outSlot * kH];
            WaitFlag<HardEvent::MTE3_V>(evOut);
            Cast(curOut, uAcc_, RoundMode::CAST_RINT, hLen);
            SetFlag<HardEvent::V_MTE3>(evOut); WaitFlag<HardEvent::V_MTE3>(evOut);
            DataCopy(outGm_[static_cast<uint64_t>(t) * kH + hOff], curOut, hLen);
            SetFlag<HardEvent::MTE3_V>(evOut);
            outSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    XllmFusedMoeDecodeTilingData td_;
    uint32_t T_ = 0U, M_ = 0U, cid_ = 0U, aivIdx_ = 0U;
    bool hasShared_ = false, hasSharedGate_ = false;
    uint32_t nAct_ = 0U, nMTiles_ = 0U;
    uint16_t actExpId_[kNumExpertsEp1], actExpOff_[kNumExpertsEp1], actExpCnt_[kNumExpertsEp1];
    uint8_t  sortedTok_[kMaxM], mtMc_[kMaxMTilesEp1];
    uint16_t origToSorted_[kMaxM], mtExpU_[kMaxMTilesEp1], mtM0_[kMaxMTilesEp1];
    TPipe pipe_;
    TBuf<TPosition::A1> aL1Buf_; TBuf<TPosition::B1> bL1Buf_;
    TBuf<TPosition::A2> aL0Buf_; TBuf<TPosition::B2> bL0Buf_; TBuf<TPosition::CO1> cL0Buf_;
    LocalTensor<bfloat16_t> aL1_, bL1_, aL0_, bL0_;
    LocalTensor<float> cL0_;
    TBuf<TPosition::VECCALC> uAccBuf_, uTmp0Buf_, uTmp1Buf_, uGateWBuf_;
    TBuf<TPosition::VECCALC> uBf0Buf_, uBf1Buf_, uOutBfBuf_, uWorkBuf_, uProbBfBuf_, uProbFBuf_;
    LocalTensor<float> uAcc_, uTmp0_, uTmp1_, uGateW_, uWork_, uProbF_;
    LocalTensor<bfloat16_t> uBf0_, uBf1_, uOutBf_, uProbBf_;
    GlobalTensor<bfloat16_t> hidGm_, wgtGm_, w13Gm_, w2Gm_, shGm_, gwGm_, outGm_;
    GlobalTensor<int32_t> idsGm_;
    GlobalTensor<float> wsG1Gm_, wsG2Gm_;
    GlobalTensor<bfloat16_t> wsActGm_;
};

// ============================================================================
// Template 2: EP=2 (E_local=128, kInter=512, kW13N=1024)
// Supports 3 zero-copy weight layouts via compile-time Ep2WeightLayout:
//   - kNzNt (TilingKey=2): logical [128, N, K] FRACTAL_NZ ([128, K/16, N, 16])
//   - kNdNt (TilingKey=3): logical [128, N, K] ND
//   - kNzNn (TilingKey=4): logical [128, K, N] FRACTAL_NZ ([128, N/16, K, 16]),
//     zero-copy shared directly with aclnnGroupedMatmulWeightNz (NZ_NN)!
// ============================================================================
enum class Ep2WeightLayout : uint32_t {
    kNzNt = 0U,
    kNdNt = 1U,
    kNzNn = 2U,
};

template <Ep2WeightLayout LAYOUT = Ep2WeightLayout::kNzNt>
class XllmFusedMoeDecodeKernelEp2 {
public:
    __aicore__ inline XllmFusedMoeDecodeKernelEp2() {}

    __aicore__ inline void Init(
        GM_ADDR hidden_states, GM_ADDR topk_ids, GM_ADDR topk_weights,
        GM_ADDR w13, GM_ADDR w2, GM_ADDR shared_out, GM_ADDR shared_gate_w,
        GM_ADDR out, GM_ADDR workspace, const XllmFusedMoeDecodeTilingData& td)
    {
        td_ = td;
        T_ = td.numTokens;
        M_ = T_ * kTopK;
        epStart_ = static_cast<int32_t>(td.epStart);
        epEnd_   = static_cast<int32_t>(td.epEnd);
        hasShared_ = (td.hasShared != 0U && shared_out != nullptr);
        hasSharedGate_ = (hasShared_ && td.hasSharedGate != 0U && shared_gate_w != nullptr);

        if ASCEND_IS_AIC {
            cid_ = GetBlockIdx();
            PreloadIdsToDCache(topk_ids, M_);
        } else {
            aivIdx_ = GetBlockIdx();
            cid_ = aivIdx_ >> 1;
        }

        hidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden_states));
        idsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids));
        wgtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(topk_weights));
        w13Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w13));
        w2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2));
        // Bypass L2 for one-shot streaming expert weights so activations & workspace stay L2-resident.
        w13Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        w2Gm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (hasShared_)     shGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_out));
        if (hasSharedGate_) gwGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_w));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        GM_ADDR ws = GetUserWorkspace(workspace);
        wsG1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + td.offWsG1));
        wsActGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws + td.offWsAct));
        wsG2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws + td.offWsG2));

        if ASCEND_IS_AIC {
            pipe_.InitBuffer(aL1Buf_, 2U * kA1SlotElems * sizeof(bfloat16_t));
            pipe_.InitBuffer(bL1Buf_, 2U * kBSlotElems * sizeof(bfloat16_t));
            pipe_.InitBuffer(aL0Buf_, 2U * kA0SlotStr * sizeof(bfloat16_t));
            pipe_.InitBuffer(bL0Buf_, 2U * kB0SlotStr * sizeof(bfloat16_t));
            pipe_.InitBuffer(cL0Buf_, 2U * kC0SlotStr * sizeof(float));
            aL1_ = aL1Buf_.Get<bfloat16_t>();
            bL1_ = bL1Buf_.Get<bfloat16_t>();
            aL0_ = aL0Buf_.Get<bfloat16_t>();
            bL0_ = bL0Buf_.Get<bfloat16_t>();
            cL0_ = cL0Buf_.Get<float>();
        }
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(uAccBuf_,    kH * sizeof(float));
            pipe_.InitBuffer(uTmp0Buf_,   kH * sizeof(float));
            pipe_.InitBuffer(uTmp1Buf_,   kH * sizeof(float));
            pipe_.InitBuffer(uGateWBuf_,  kH * sizeof(float));
            pipe_.InitBuffer(uBf0Buf_,    kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uBf1Buf_,    kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uOutBfBuf_,  2U * kH * sizeof(bfloat16_t));
            pipe_.InitBuffer(uWorkBuf_,   512U * sizeof(float));
            pipe_.InitBuffer(uProbBfBuf_, kMaxM * sizeof(bfloat16_t));
            pipe_.InitBuffer(uProbFBuf_,  kMaxM * sizeof(float));
            uAcc_    = uAccBuf_.Get<float>();
            uTmp0_   = uTmp0Buf_.Get<float>();
            uTmp1_   = uTmp1Buf_.Get<float>();
            uGateW_  = uGateWBuf_.Get<float>();
            uBf0_    = uBf0Buf_.Get<bfloat16_t>();
            uBf1_    = uBf1Buf_.Get<bfloat16_t>();
            uOutBf_  = uOutBfBuf_.Get<bfloat16_t>();
            uWork_   = uWorkBuf_.Get<float>();
            uProbBf_ = uProbBfBuf_.Get<bfloat16_t>();
            uProbF_  = uProbFBuf_.Get<float>();
        }

        BuildActiveExpertsEp2();
    }

    __aicore__ inline void Process()
    {
        PipeBarrier<PIPE_ALL>();
        if (nMTiles_ > 0U) {
            const bool useN256 = (nMTiles_ >= 12U);
            if ASCEND_IS_AIC {
                if (useN256) RunStage1AicEp2N256();
                else         RunStage1AicEp2();
            }
            SyncAll<false>();
            if ASCEND_IS_AIV { RunStage15SwiGluAivEp2(); }
            SyncAll<false>();
            if ASCEND_IS_AIC {
                if (useN256) RunStage2AicEp2N256();
                else         RunStage2AicEp2();
            }
            SyncAll<false>();
        }
        if ASCEND_IS_AIV { RunStage3CombineAivEp2(); }
    }

private:
    __aicore__ inline void BuildActiveExpertsEp2()
    {
        uint16_t counts[kNumExpertsEp2];
        uint16_t writePos[kNumExpertsEp2];
        uint16_t localIds[kMaxM];
        for (uint32_t e = 0; e < kNumExpertsEp2; ++e) counts[e] = 0U;

        if ASCEND_IS_AIV {
            // Bulk MTE2 load of topk_ids into UB (M_ = T_*8 -> M_*4B = T_*32B, always 32B-aligned).
            auto uIds = uTmp0_.ReinterpretCast<int32_t>();
            DataCopy(uIds, idsGm_, M_);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t idx = 0; idx < M_; ++idx) {
                int32_t e = uIds.GetValue(idx);
                if (e >= epStart_ && e < epEnd_) {
                    uint32_t le32 = static_cast<uint32_t>(e - epStart_);
                    if (le32 < kNumExpertsEp2) {
                        uint16_t le = static_cast<uint16_t>(le32);
                        localIds[idx] = le;
                        counts[le] = static_cast<uint16_t>(counts[le] + 1U);
                    } else {
                        localIds[idx] = 0xFFFFU;
                    }
                } else {
                    localIds[idx] = 0xFFFFU;
                }
            }
            SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);
            SetFlag<HardEvent::S_V>(0);    WaitFlag<HardEvent::S_V>(0);
        } else {
            for (uint32_t idx = 0; idx < M_; ++idx) {
                int32_t e = idsGm_.GetValue(idx);
                if (e >= epStart_ && e < epEnd_) {
                    uint32_t le32 = static_cast<uint32_t>(e - epStart_);
                    if (le32 < kNumExpertsEp2) {
                        uint16_t le = static_cast<uint16_t>(le32);
                        localIds[idx] = le;
                        counts[le] = static_cast<uint16_t>(counts[le] + 1U);
                    } else {
                        localIds[idx] = 0xFFFFU;
                    }
                } else {
                    localIds[idx] = 0xFFFFU;
                }
            }
        }

        uint32_t nAct = 0U, off = 0U, nMT = 0U;
        for (uint32_t e = 0; e < kNumExpertsEp2; ++e) {
            uint16_t c = counts[e];
            if (c > 0U) {
                actExpId_[nAct]  = static_cast<uint16_t>(e);
                actExpOff_[nAct] = static_cast<uint16_t>(off);
                actExpCnt_[nAct] = c;
                writePos[e]      = static_cast<uint16_t>(off);
                for (uint32_t m0 = 0U; m0 < c; m0 += kMPad) {
                    uint32_t rem = c - m0;
                    mtExpU_[nMT] = static_cast<uint16_t>(nAct);
                    mtM0_[nMT]   = static_cast<uint16_t>(m0);
                    mtMc_[nMT]   = static_cast<uint8_t>(rem < kMPad ? rem : kMPad);
                    ++nMT;
                }
                off += c;
                ++nAct;
            }
        }
        nAct_ = nAct;
        actTotal_ = off;
        nMTiles_ = nMT;

        for (uint32_t idx = 0; idx < M_; ++idx) {
            uint16_t le = localIds[idx];
            if (le == 0xFFFFU) {
                origToSorted_[idx] = 0xFFFFU;
            } else {
                uint16_t pos = writePos[le];
                writePos[le] = static_cast<uint16_t>(pos + 1U);
                sortedTok_[pos]    = static_cast<uint8_t>(idx >> 3);
                origToSorted_[idx] = pos;
            }
        }
    }

    __aicore__ inline void CopyGmNdToL1Nz(
        const LocalTensor<bfloat16_t>& dstL1,
        const GlobalTensor<bfloat16_t>& srcGm,
        uint32_t rowsAct, uint32_t rowsAlign, uint32_t cols)
    {
        Nd2NzParams p;
        p.ndNum = 1; p.nValue = rowsAct; p.dValue = cols; p.srcDValue = cols;
        p.dstNzC0Stride = rowsAlign; p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
        DataCopy(dstL1, srcGm, p);
    }

    __aicore__ inline void LoadA16x128(
        const LocalTensor<bfloat16_t>& dstL0A,
        const LocalTensor<bfloat16_t>& srcAL1, uint32_t k0Blk)
    {
        LoadData2DParams p;
        p.startIndex = static_cast<uint16_t>(k0Blk);
        p.repeatTimes = 8; p.srcStride = 1; p.dstGap = 0; p.ifTranspose = false;
        LoadData(dstL0A, srcAL1, p);
    }

    // Load B [128, nSub] from L1 into L0B:
    //   - kNzNt / kNdNt: L1 is [K1_chunk, nSub/16, 16_n, 16_k] (native L0B ZN) -> LoadData2D
    //   - kNzNn:         L1 is [nSub/16, kLoad/16, 16_k, 16_n] (FRACTAL_NZ_NN) -> LoadData3D(enTranspose=1)
    __aicore__ inline void LoadB128xN_Ep2(
        const LocalTensor<bfloat16_t>& dstL0B,
        const LocalTensor<bfloat16_t>& srcBL1,
        uint32_t k1Offset, uint32_t kLoad, uint32_t nSub)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            LoadData3DParamsV2<bfloat16_t> p;
            p.l1H = static_cast<uint16_t>(kLoad / 16U);
            p.l1W = 16; p.padList[0] = 0; p.padList[1] = 0; p.padList[2] = 0; p.padList[3] = 0;
            p.kExtension = static_cast<uint16_t>(nSub);
            p.mExtension = static_cast<uint16_t>(kKSub);
            p.kStartPt = 0; p.mStartPt = static_cast<uint16_t>(k1Offset * 16U);
            p.strideW = 1; p.strideH = 1; p.filterW = 1; p.filterH = 1;
            p.dilationFilterW = 1; p.dilationFilterH = 1;
            p.enTranspose = 1; p.fMatrixCtrl = 0;
            p.channelSize = static_cast<uint16_t>(nSub);
            LoadData(dstL0B, srcBL1, p);
            return;
        }
        const uint32_t n1 = nSub >> 4;
        const uint32_t startFractal = k1Offset * n1;
        LoadData2DParams p;
        p.startIndex = static_cast<uint16_t>(startFractal);
        p.repeatTimes = static_cast<uint8_t>(8U * n1); // 8 K1 blocks * (nSub/16) N1 blocks
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(dstL0B, srcBL1, p);
    }

    // Prefetch half of K (K_half=1024 -> 64 K1 blocks) x nSub=64 = 65536 bf16 (128 KB):
    //   - kNzNn: w13 [128, N1=64, K=2048, 16] -> 4 x 32 KB contiguous bursts!
    //   - kNzNt: w13 [128, K1=128, N=1024, 16] -> 64 x 2 KB bursts
    //   - kNdNt: w13 [128, N=1024, K=2048] ND  -> Nd2Nz
    __aicore__ inline void PrefetchW13Half_Ep2(
        const LocalTensor<bfloat16_t>& dstBL1,
        uint32_t expId, uint32_t ic, uint32_t kh)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kW13NEp2);
            const uint64_t nBase   = static_cast<uint64_t>(ic) * (4ULL * kH * 16ULL);
            const uint64_t kBase   = static_cast<uint64_t>(kh) * (1024ULL * 16ULL);
            DataCopyParams dp;
            dp.blockCount = 4U;     // 4 N1 blocks (= 64 N elements)
            dp.blockLen   = 1024U;  // 1024 * 16 bf16 = 32 KB burst!
            dp.srcStride  = 1024U;  // skip other K_half (1024 * 16 bf16 = 1024 blocks of 32B)
            dp.dstStride  = 0U;
            DataCopy(dstBL1, w13Gm_[expBase + nBase + kBase], dp);
            return;
        }
        if constexpr (LAYOUT == Ep2WeightLayout::kNdNt) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kW13NEp2 * kH);
            const uint64_t nOff    = static_cast<uint64_t>(ic) * 64ULL * kH;
            const uint64_t kOff    = static_cast<uint64_t>(kh) * 1024ULL;
            Nd2NzParams p;
            p.ndNum = 1; p.nValue = 64U; p.dValue = 1024U; p.srcDValue = kH;
            p.dstNzC0Stride = 64U; p.dstNzNStride = 1U;
            p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
            DataCopy(dstBL1, w13Gm_[expBase + nOff + kOff], p);
            return;
        }
        const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kW13NEp2);
        const uint64_t kBase   = static_cast<uint64_t>(kh) * (64ULL * kW13NEp2 * 16ULL);
        const uint64_t nBase   = static_cast<uint64_t>(ic) * (64ULL * 16ULL);
        DataCopyParams dp;
        dp.blockCount = 64U;    // 64 K1 blocks (= 1024 K elements)
        dp.blockLen   = 64U;    // 64 * 16 bf16 = 2048 B = 64 * 32B
        dp.srcStride  = 960U;   // (1024 - 64) * 16 * 2 / 32 = 960 blocks
        dp.dstStride  = 0U;
        DataCopy(dstBL1, w13Gm_[expBase + kBase + nBase], dp);
    }

    // Prefetch full K=512 (32 K1 blocks) x nSub=128 = 65536 bf16 (128 KB):
    //   - kNzNn: w2 [128, N1=128, K=512, 16] -> SINGLE 128 KB contiguous HBM burst!
    //   - kNzNt: w2 [128, K1=32, N=2048, 16] -> 32 x 4 KB bursts
    //   - kNdNt: w2 [128, N=2048, K=512] ND  -> Nd2Nz
    __aicore__ inline void PrefetchW2Tile_Ep2(
        const LocalTensor<bfloat16_t>& dstBL1,
        uint32_t expId, uint32_t nb)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kInterEp2 * kH);
            const uint64_t nBase   = static_cast<uint64_t>(nb) * (8ULL * kInterEp2 * 16ULL);
            DataCopy(dstBL1, w2Gm_[expBase + nBase], 128U * kInterEp2);
            return;
        }
        if constexpr (LAYOUT == Ep2WeightLayout::kNdNt) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kInterEp2);
            const uint64_t nOff    = static_cast<uint64_t>(nb) * 128ULL * kInterEp2;
            Nd2NzParams p;
            p.ndNum = 1; p.nValue = 128U; p.dValue = kInterEp2; p.srcDValue = kInterEp2;
            p.dstNzC0Stride = 128U; p.dstNzNStride = 1U;
            p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
            DataCopy(dstBL1, w2Gm_[expBase + nOff], p);
            return;
        }
        const uint64_t expBase = static_cast<uint64_t>(expId) * (kInterEp2 * kH);
        const uint64_t nBase   = static_cast<uint64_t>(nb) * (128ULL * 16ULL);
        DataCopyParams dp;
        dp.blockCount = 32U;    // 32 K1 blocks (= 512 K elements)
        dp.blockLen   = 128U;   // 128 * 16 bf16 = 4096 B = 128 * 32B
        dp.srcStride  = 1920U;  // (2048 - 128) * 16 * 2 / 32 = 1920 blocks
        dp.dstStride  = 0U;
        DataCopy(dstBL1, w2Gm_[expBase + nBase], dp);
    }

    __aicore__ inline void LoadAForStage1(const LocalTensor<bfloat16_t>& dstAL1, uint32_t mt)
    {
        const uint32_t u = mtExpU_[mt];
        const uint32_t off = actExpOff_[u] + mtM0_[mt];
        const uint32_t mc = mtMc_[mt];
        for (uint32_t r = 0; r < mc; ++r) {
            const uint32_t tok = sortedTok_[off + r];
            CopyGmNdToL1Nz(dstAL1[r * 16U], hidGm_[static_cast<uint64_t>(tok) * kH], 1U, kMPad, kH);
        }
    }

    __aicore__ inline void LoadA16x64(
        const LocalTensor<bfloat16_t>& dstL0A,
        const LocalTensor<bfloat16_t>& srcAL1, uint32_t k0Blk)
    {
        LoadData2DParams p;
        p.startIndex  = static_cast<uint16_t>(k0Blk);
        p.repeatTimes = 4;
        p.srcStride   = 1;
        p.dstGap      = 0;
        p.ifTranspose = false;
        LoadData(dstL0A, srcAL1, p);
    }

    // Load packed [64_K, 256_N] (64 fractals = 32 KB) from bL1 -> L0B:
    //   - kNzNt / kNdNt: single LoadData2D(64)
    //   - kNzNn:         LoadData3D(l1H=16, kExtension=256, mExtension=64, enTranspose=1)
    __aicore__ inline void LoadB64x256_Ep2(
        const LocalTensor<bfloat16_t>& dstL0B,
        const LocalTensor<bfloat16_t>& srcBL1, uint32_t kSubIdx)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            LoadData3DParamsV2<bfloat16_t> p;
            p.l1H = 16; p.l1W = 16;
            p.padList[0] = 0; p.padList[1] = 0; p.padList[2] = 0; p.padList[3] = 0;
            p.kExtension = 256; p.mExtension = 64;
            p.kStartPt = 0; p.mStartPt = static_cast<uint16_t>(kSubIdx * 64U);
            p.strideW = 1; p.strideH = 1; p.filterW = 1; p.filterH = 1;
            p.dilationFilterW = 1; p.dilationFilterH = 1;
            p.enTranspose = 1; p.fMatrixCtrl = 0;
            p.channelSize = 256;
            LoadData(dstL0B, srcBL1, p);
            return;
        }
        LoadData2DParams p;
        p.startIndex  = static_cast<uint16_t>(kSubIdx * 64U); // 4 K1 * 16 N1 = 64 fractals per kSub=64
        p.repeatTimes = 64;
        p.srcStride   = 1;
        p.dstGap      = 0;
        p.ifTranspose = false;
        LoadData(dstL0B, srcBL1, p);
    }

    // Prefetch 128KB tile [kChunk=256 (16 K1), nSub=256 (16 N1)] from w13:
    //   - kNzNn: [128, N1=64, K=2048, 16] -> 16 x 8 KB contiguous bursts!
    //   - kNzNt: [128, K1=128, N=1024, 16] -> 16 x 8 KB contiguous bursts!
    //   - kNdNt: [128, N=1024, K=2048] ND  -> Nd2Nz
    __aicore__ inline void PrefetchW13Chunk256_Ep2(
        const LocalTensor<bfloat16_t>& dstBL1,
        uint32_t expId, uint32_t ic, uint32_t kc)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kW13NEp2);
            const uint64_t nBase   = static_cast<uint64_t>(ic) * (16ULL * kH * 16ULL);
            const uint64_t kBase   = static_cast<uint64_t>(kc) * (256ULL * 16ULL);
            DataCopyParams dp;
            dp.blockCount = 16U;    // 16 N1 slices (= 256 N elements)
            dp.blockLen   = 256U;   // 256 * 16 bf16 = 8192 B = 256 * 32B (8 KB burst!)
            dp.srcStride  = 1792U;  // (2048 - 256) * 16 * 2 / 32 = 1792 blocks
            dp.dstStride  = 0U;
            DataCopy(dstBL1, w13Gm_[expBase + nBase + kBase], dp);
            return;
        }
        if constexpr (LAYOUT == Ep2WeightLayout::kNdNt) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kW13NEp2 * kH);
            const uint64_t nOff    = static_cast<uint64_t>(ic) * 256ULL * kH;
            const uint64_t kOff    = static_cast<uint64_t>(kc) * 256ULL;
            Nd2NzParams p;
            p.ndNum = 1; p.nValue = 256U; p.dValue = 256U; p.srcDValue = kH;
            p.dstNzC0Stride = 256U; p.dstNzNStride = 1U;
            p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
            DataCopy(dstBL1, w13Gm_[expBase + nOff + kOff], p);
            return;
        }
        const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kW13NEp2);
        const uint64_t kBase   = static_cast<uint64_t>(kc) * (16ULL * kW13NEp2 * 16ULL);
        const uint64_t nBase   = static_cast<uint64_t>(ic) * (256ULL * 16ULL);
        DataCopyParams dp;
        dp.blockCount = 16U;    // 16 K1 slices (= 256 K elements)
        dp.blockLen   = 256U;   // 256 * 16 bf16 = 8192 B = 256 * 32B (8 KB burst!)
        dp.srcStride  = 768U;   // (1024 - 256) * 16 * 2 / 32 = 768 blocks
        dp.dstStride  = 0U;
        DataCopy(dstBL1, w13Gm_[expBase + kBase + nBase], dp);
    }

    // Prefetch 128KB tile [kChunk=256 (16 K1), nSub=256 (16 N1)] from w2:
    //   - kNzNn: [128, N1=128, K=512, 16] -> 16 x 8 KB contiguous bursts!
    //   - kNzNt: [128, K1=32, N=2048, 16] -> 16 x 8 KB contiguous bursts!
    //   - kNdNt: [128, N=2048, K=512] ND  -> Nd2Nz
    __aicore__ inline void PrefetchW2Chunk256_Ep2(
        const LocalTensor<bfloat16_t>& dstBL1,
        uint32_t expId, uint32_t nb, uint32_t kh)
    {
        if constexpr (LAYOUT == Ep2WeightLayout::kNzNn) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kInterEp2 * kH);
            const uint64_t nBase   = static_cast<uint64_t>(nb) * (16ULL * kInterEp2 * 16ULL);
            const uint64_t kBase   = static_cast<uint64_t>(kh) * (256ULL * 16ULL);
            DataCopyParams dp;
            dp.blockCount = 16U;    // 16 N1 slices (= 256 N elements)
            dp.blockLen   = 256U;   // 8 KB burst!
            dp.srcStride  = 256U;   // (512 - 256) * 16 * 2 / 32 = 256 blocks
            dp.dstStride  = 0U;
            DataCopy(dstBL1, w2Gm_[expBase + nBase + kBase], dp);
            return;
        }
        if constexpr (LAYOUT == Ep2WeightLayout::kNdNt) {
            const uint64_t expBase = static_cast<uint64_t>(expId) * (kH * kInterEp2);
            const uint64_t nOff    = static_cast<uint64_t>(nb) * 256ULL * kInterEp2;
            const uint64_t kOff    = static_cast<uint64_t>(kh) * 256ULL;
            Nd2NzParams p;
            p.ndNum = 1; p.nValue = 256U; p.dValue = 256U; p.srcDValue = kInterEp2;
            p.dstNzC0Stride = 256U; p.dstNzNStride = 1U;
            p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
            DataCopy(dstBL1, w2Gm_[expBase + nOff + kOff], p);
            return;
        }
        const uint64_t expBase = static_cast<uint64_t>(expId) * (kInterEp2 * kH);
        const uint64_t kBase   = static_cast<uint64_t>(kh) * (16ULL * kH * 16ULL);
        const uint64_t nBase   = static_cast<uint64_t>(nb) * (256ULL * 16ULL);
        DataCopyParams dp;
        dp.blockCount = 16U;    // 16 K1 slices (= 256 K elements = half of K=512)
        dp.blockLen   = 256U;   // 8 KB burst!
        dp.srcStride  = 1792U;  // (2048 - 256) * 16 * 2 / 32 = 1792 blocks
        dp.dstStride  = 0U;
        DataCopy(dstBL1, w2Gm_[expBase + kBase + nBase], dp);
    }

    // ===================== Stage 1 EP=2 N=256 8KB-BURST BALANCED MODE (v12+) =====================
    // 4 N-chunks/expert -> 94%+ load balance across 24 AIC cores for nMTiles >= 12 (T=4,8,16,32,64!)
    // True 2-slot L0A/L0B ping-pong + M_blk*N_blk=16 (>=10) lock-free Mmad accumulation!
    __aicore__ inline void RunStage1AicEp2N256()
    {
        constexpr uint32_t kN1Sub    = 256U;
        constexpr uint32_t kN1Chunks = 4U; // 1024 / 256
        const uint32_t totalTasks = nMTiles_ * kN1Chunks;
        const uint32_t base   = totalTasks / td_.numAic;
        const uint32_t rem    = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::M_MTE1>(EV_L0_0);     SetFlag<HardEvent::M_MTE1>(EV_L0_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);

        {
            const uint32_t mt0 = tStart >> 2;
            const uint32_t ic0 = tStart & 3U;
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            LoadAForStage1(aL1_[0], mt0);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW13Chunk256_Ep2(bL1_[0], actExpId_[mtExpU_[mt0]], ic0, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }

        uint32_t aSlot = 0U, cSlot = 0U, bSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t task = tStart + ti;
            const uint32_t mt   = task >> 2;
            const uint32_t ic   = task & 3U;
            const uint32_t u    = mtExpU_[mt];
            const uint32_t off  = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc   = mtMc_[mt];
            const uint32_t eid  = actExpId_[u];
            const bool firstOfMt = (ti == 0U) || (mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (((task + 1U) >> 2) != mt);
            prevMt = mt;

            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;
            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::FIX_M>(evC);

            const auto curAL1 = aL1_[aSlot * kA1SlotElems];
            const auto curCL0 = cL0_[cSlot * kC0SlotStr];

            // 8 kChunks of 256 K (= 2048 K), 100% double-buffered in bL1[0]/bL1[1] + L0A/L0B[0/1]
            for (uint32_t kc = 0U; kc < 8U; ++kc) {
                const int32_t  evB    = (bSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
                const uint32_t nbSlot = 1U - bSlot;
                const int32_t  evNB   = (nbSlot == 0U) ? EV_BL1_0 : EV_BL1_1;

                if (kc + 1U < 8U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                    PrefetchW13Chunk256_Ep2(bL1_[nbSlot * kBSlotElems], eid, ic, kc + 1U);
                    SetFlag<HardEvent::MTE2_MTE1>(evNB);
                } else if (ti + 1U < tCnt) {
                    const uint32_t nTask = task + 1U;
                    const uint32_t nMt   = nTask >> 2;
                    const uint32_t nIc   = nTask & 3U;
                    WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                    PrefetchW13Chunk256_Ep2(bL1_[nbSlot * kBSlotElems], actExpId_[mtExpU_[nMt]], nIc, 0U);
                    SetFlag<HardEvent::MTE2_MTE1>(evNB);
                    if (nMt != mt) {
                        const uint32_t naSlot = 1U - aSlot;
                        const int32_t  evNA   = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                        WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                        LoadAForStage1(aL1_[naSlot * kA1SlotElems], nMt);
                        SetFlag<HardEvent::MTE2_MTE1>(evNA);
                    }
                }

                WaitFlag<HardEvent::MTE2_MTE1>(evB);
                const auto curBL1 = bL1_[bSlot * kBSlotElems];

                // 4 sub-steps of kSub=64 with static 2-slot L0A/L0B ping-pong (M_blk*N_blk=16 >= 10)
                for (uint32_t ks = 0U; ks < 4U; ks += 2U) {
                    WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                    LoadA16x64(aL0_[0], curAL1, (kc * 16U) + ks * 4U);
                    LoadB64x256_Ep2(bL0_[0], curBL1, ks);
                    SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                    WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                    MmadParams mp0; mp0.m = kMPad; mp0.n = kN1Sub; mp0.k = 64U;
                    mp0.cmatrixInitVal = (kc == 0U && ks == 0U); mp0.cmatrixSource = false;
                    Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                    SetFlag<HardEvent::M_MTE1>(EV_L0_0);

                    WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
                    LoadA16x64(aL0_[kA0SlotStr], curAL1, (kc * 16U) + (ks + 1U) * 4U);
                    LoadB64x256_Ep2(bL0_[kB0SlotStr], curBL1, ks + 1U);
                    SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                    WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                    MmadParams mp1; mp1.m = kMPad; mp1.n = kN1Sub; mp1.k = 64U;
                    mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                    Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                    SetFlag<HardEvent::M_MTE1>(EV_L0_1);
                }
                SetFlag<HardEvent::MTE1_MTE2>(evB);
                bSlot = nbSlot;
            }
            if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);

            SetFlag<HardEvent::M_FIX>(evC);
            WaitFlag<HardEvent::M_FIX>(evC);
            FixpipeParamsV220 fp;
            fp.nSize = kN1Sub; fp.mSize = static_cast<uint16_t>(mc);
            fp.srcStride = kMPad; fp.dstStride = kW13NEp2; fp.ndNum = 1U;
            Fixpipe(wsG1Gm_[static_cast<uint64_t>(off) * kW13NEp2 + ic * kN1Sub], curCL0, fp);
            SetFlag<HardEvent::FIX_M>(evC);
            cSlot ^= 1U;
            if (lastOfMt) aSlot ^= 1U;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0_0);     WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 2 EP=2 N=256 8KB-BURST BALANCED MODE (v12+) =====================
    // 8 N-chunks/expert -> 97% load balance across 24 AIC cores, 8KB bursts, 2 kChunks (kh=0,1)
    __aicore__ inline void RunStage2AicEp2N256()
    {
        constexpr uint32_t kN2Sub    = 256U;
        constexpr uint32_t kN2Chunks = 8U; // 2048 / 256
        constexpr uint32_t kA1S2Str  = kMPad * kInterEp2; // 16 KB
        const uint32_t totalTasks = nMTiles_ * kN2Chunks;
        const uint32_t base   = totalTasks / td_.numAic;
        const uint32_t rem    = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::M_MTE1>(EV_L0_0);     SetFlag<HardEvent::M_MTE1>(EV_L0_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);

        {
            const uint32_t mt0 = tStart >> 3;
            const uint32_t nb0 = tStart & 7U;
            const uint32_t u0  = mtExpU_[mt0];
            const uint32_t off0 = actExpOff_[u0] + mtM0_[mt0];
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            CopyGmNdToL1Nz(aL1_[0], wsActGm_[static_cast<uint64_t>(off0) * kInterEp2],
                           mtMc_[mt0], kMPad, kInterEp2);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW2Chunk256_Ep2(bL1_[0], actExpId_[u0], nb0, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }

        uint32_t aSlot = 0U, cSlot = 0U, bSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t task = tStart + ti;
            const uint32_t mt   = task >> 3;
            const uint32_t nb   = task & 7U;
            const uint32_t u    = mtExpU_[mt];
            const uint32_t off  = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc   = mtMc_[mt];
            const uint32_t eid  = actExpId_[u];
            const bool firstOfMt = (ti == 0U) || (mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (((task + 1U) >> 3) != mt);
            prevMt = mt;

            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;
            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::FIX_M>(evC);

            const auto curAL1 = aL1_[aSlot * kA1S2Str];
            const auto curCL0 = cL0_[cSlot * kC0SlotStr];

            for (uint32_t kh = 0U; kh < 2U; ++kh) {
                const int32_t  evB    = (bSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
                const uint32_t nbSlot = 1U - bSlot;
                const int32_t  evNB   = (nbSlot == 0U) ? EV_BL1_0 : EV_BL1_1;

                if (kh == 0U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                    PrefetchW2Chunk256_Ep2(bL1_[nbSlot * kBSlotElems], eid, nb, 1U);
                    SetFlag<HardEvent::MTE2_MTE1>(evNB);
                } else if (ti + 1U < tCnt) {
                    const uint32_t nTask = task + 1U;
                    const uint32_t nMt   = nTask >> 3;
                    const uint32_t nNb   = nTask & 7U;
                    const uint32_t nU    = mtExpU_[nMt];
                    WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                    PrefetchW2Chunk256_Ep2(bL1_[nbSlot * kBSlotElems], actExpId_[nU], nNb, 0U);
                    SetFlag<HardEvent::MTE2_MTE1>(evNB);
                    if (nMt != mt) {
                        const uint32_t naSlot = 1U - aSlot;
                        const int32_t  evNA   = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                        const uint32_t nOff   = actExpOff_[nU] + mtM0_[nMt];
                        WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                        CopyGmNdToL1Nz(aL1_[naSlot * kA1S2Str],
                                       wsActGm_[static_cast<uint64_t>(nOff) * kInterEp2],
                                       mtMc_[nMt], kMPad, kInterEp2);
                        SetFlag<HardEvent::MTE2_MTE1>(evNA);
                    }
                }

                WaitFlag<HardEvent::MTE2_MTE1>(evB);
                const auto curBL1 = bL1_[bSlot * kBSlotElems];

                for (uint32_t ks = 0U; ks < 4U; ks += 2U) {
                    WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                    LoadA16x64(aL0_[0], curAL1, (kh * 16U) + ks * 4U);
                    LoadB64x256_Ep2(bL0_[0], curBL1, ks);
                    SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                    WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                    MmadParams mp0; mp0.m = kMPad; mp0.n = kN2Sub; mp0.k = 64U;
                    mp0.cmatrixInitVal = (kh == 0U && ks == 0U); mp0.cmatrixSource = false;
                    Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                    SetFlag<HardEvent::M_MTE1>(EV_L0_0);

                    WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
                    LoadA16x64(aL0_[kA0SlotStr], curAL1, (kh * 16U) + (ks + 1U) * 4U);
                    LoadB64x256_Ep2(bL0_[kB0SlotStr], curBL1, ks + 1U);
                    SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                    WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                    MmadParams mp1; mp1.m = kMPad; mp1.n = kN2Sub; mp1.k = 64U;
                    mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                    Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                    SetFlag<HardEvent::M_MTE1>(EV_L0_1);
                }
                SetFlag<HardEvent::MTE1_MTE2>(evB);
                bSlot = nbSlot;
            }
            if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);

            SetFlag<HardEvent::M_FIX>(evC);
            WaitFlag<HardEvent::M_FIX>(evC);
            FixpipeParamsV220 fp;
            fp.nSize = kN2Sub; fp.mSize = static_cast<uint16_t>(mc);
            fp.srcStride = kMPad; fp.dstStride = kH; fp.ndNum = 1U;
            Fixpipe(wsG2Gm_[static_cast<uint64_t>(off) * kH + nb * kN2Sub], curCL0, fp);
            SetFlag<HardEvent::FIX_M>(evC);
            cSlot ^= 1U;
            if (lastOfMt) aSlot ^= 1U;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0_0);     WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 1 EP=2: w13 [128, 1024, 2048] / [128, 2048, 1024] =====================
    __aicore__ inline void RunStage1AicEp2()
    {
        constexpr uint32_t kN1Sub    = 64U;
        constexpr uint32_t kN1Chunks = kW13NEp2 / kN1Sub;  // 16
        const uint32_t totalTasks = nMTiles_ * kN1Chunks;
        const uint32_t base = totalTasks / td_.numAic;
        const uint32_t rem  = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::M_MTE1>(EV_L0_0);     SetFlag<HardEvent::M_MTE1>(EV_L0_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);

        const bool singleTokReuse = (T_ == 1U);
        {
            const uint32_t mt0 = tStart >> 4;
            const uint32_t ic0 = tStart & 15U;
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            if (singleTokReuse) CopyGmNdToL1Nz(aL1_[0], hidGm_[0], 1U, kMPad, kH);
            else LoadAForStage1(aL1_[0], mt0);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW13Half_Ep2(bL1_[0], actExpId_[mtExpU_[mt0]], ic0, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }

        uint32_t aSlot = 0U, cSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t task = tStart + ti;
            const uint32_t mt   = task >> 4;
            const uint32_t ic   = task & 15U;
            const uint32_t u    = mtExpU_[mt];
            const uint32_t off  = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc   = mtMc_[mt];
            const bool firstOfMt = (ti == 0U) || (!singleTokReuse && mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (!singleTokReuse && ((task + 1U) >> 4) != mt);
            prevMt = mt;

            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;

            // Prefetch kh=1 into bL1[1] while computing kh=0 from bL1[0]
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
            PrefetchW13Half_Ep2(bL1_[kBSlotElems], actExpId_[u], ic, 1U);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_1);

            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
            WaitFlag<HardEvent::FIX_M>(evC);

            const auto curAL1 = aL1_[aSlot * kA1SlotElems];
            const auto curCL0 = cL0_[cSlot * kC0SlotStr];
            // Compute kh=0 (k = 0..1023 -> 8 sub-steps of kSub=128 with static 2-slot L0A/L0B ping-pong)
            for (uint32_t ks = 0U; ks < 8U; ks += 2U) {
                WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                LoadA16x128(aL0_[0], curAL1, ks * 8U);
                LoadB128xN_Ep2(bL0_[0], bL1_[0], ks * 8U, 1024U, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                MmadParams mp0; mp0.m = kMPad; mp0.n = kN1Sub; mp0.k = kKSub;
                mp0.cmatrixInitVal = (ks == 0U); mp0.cmatrixSource = false;
                Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_0);

                WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
                LoadA16x128(aL0_[kA0SlotStr], curAL1, (ks + 1U) * 8U);
                LoadB128xN_Ep2(bL0_[kB0SlotStr], bL1_[0], (ks + 1U) * 8U, 1024U, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                MmadParams mp1; mp1.m = kMPad; mp1.n = kN1Sub; mp1.k = kKSub;
                mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_1);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);

            // Prefetch next task's kh=0 into bL1[0] (and next aL1 if mt changes) while computing kh=1!
            if (ti + 1U < tCnt) {
                const uint32_t nTask = task + 1U;
                const uint32_t nMt   = nTask >> 4;
                const uint32_t nIc   = nTask & 15U;
                WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
                PrefetchW13Half_Ep2(bL1_[0], actExpId_[mtExpU_[nMt]], nIc, 0U);
                SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
                if (!singleTokReuse && nMt != mt) {
                    const uint32_t naSlot = 1U - aSlot;
                    const int32_t evNA = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                    WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                    LoadAForStage1(aL1_[naSlot * kA1SlotElems], nMt);
                    SetFlag<HardEvent::MTE2_MTE1>(evNA);
                }
            }

            WaitFlag<HardEvent::MTE2_MTE1>(EV_BL1_1);
            // Compute kh=1 (k = 1024..2047 -> 8 sub-steps of kSub=128 with static 2-slot L0A/L0B ping-pong)
            for (uint32_t ks = 0U; ks < 8U; ks += 2U) {
                WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                LoadA16x128(aL0_[0], curAL1, (8U + ks) * 8U);
                LoadB128xN_Ep2(bL0_[0], bL1_[kBSlotElems], ks * 8U, 1024U, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                MmadParams mp0; mp0.m = kMPad; mp0.n = kN1Sub; mp0.k = kKSub;
                mp0.cmatrixInitVal = false; mp0.cmatrixSource = false;
                Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_0);

                WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
                LoadA16x128(aL0_[kA0SlotStr], curAL1, (9U + ks) * 8U);
                LoadB128xN_Ep2(bL0_[kB0SlotStr], bL1_[kBSlotElems], (ks + 1U) * 8U, 1024U, kN1Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                MmadParams mp1; mp1.m = kMPad; mp1.n = kN1Sub; mp1.k = kKSub;
                mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_1);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
            if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);

            SetFlag<HardEvent::M_FIX>(evC);
            WaitFlag<HardEvent::M_FIX>(evC);
            FixpipeParamsV220 fp;
            fp.nSize = kN1Sub; fp.mSize = static_cast<uint16_t>(mc);
            fp.srcStride = kMPad; fp.dstStride = kW13NEp2; fp.ndNum = 1U;
            Fixpipe(wsG1Gm_[static_cast<uint64_t>(off) * kW13NEp2 + ic * kN1Sub],
                    curCL0, fp);
            SetFlag<HardEvent::FIX_M>(evC);
            cSlot ^= 1U;
            if (!singleTokReuse && lastOfMt) aSlot ^= 1U;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0_0);     WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 1.5 EP=2: SwiGLU [actTotal_, 1024 -> 512] =====================
    __aicore__ inline void RunStage15SwiGluAivEp2()
    {
        const uint32_t nAiv = td_.numAic * 2U;
        const uint32_t base = actTotal_ / nAiv;
        const uint32_t rem  = actTotal_ % nAiv;
        const uint32_t rStart = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        const uint32_t rCnt   = base + (aivIdx_ < rem ? 1U : 0U);
        if (rCnt == 0U) return;
        constexpr uint32_t kBatchR = 2U; // 2 * 1024 floats = 8 KB fits uTmp0_
        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        uint32_t outSlot = 0U;
        for (uint32_t r0 = rStart; r0 < rStart + rCnt; r0 += kBatchR) {
            const uint32_t nr = (r0 + kBatchR <= rStart + rCnt) ? kBatchR : (rStart + rCnt - r0);
            DataCopy(uTmp0_, wsG1Gm_[static_cast<uint64_t>(r0) * kW13NEp2], nr * kW13NEp2);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            for (uint32_t i = 0; i < nr; ++i) {
                DataCopy(uAcc_[i * kInterEp2],  uTmp0_[i * kW13NEp2],             kInterEp2);
                DataCopy(uTmp1_[i * kInterEp2], uTmp0_[i * kW13NEp2 + kInterEp2], kInterEp2);
            }
            PipeBarrier<PIPE_V>();
            const uint32_t nElems = nr * kInterEp2;
            Muls(uTmp0_, uAcc_, -1.0f, nElems); PipeBarrier<PIPE_V>();
            Exp(uTmp0_, uTmp0_, nElems);        PipeBarrier<PIPE_V>();
            Adds(uTmp0_, uTmp0_, 1.0f, nElems); PipeBarrier<PIPE_V>();
            Div(uAcc_, uAcc_, uTmp0_, nElems);  PipeBarrier<PIPE_V>();
            Mul(uAcc_, uAcc_, uTmp1_, nElems);  PipeBarrier<PIPE_V>();
            const int32_t evOut = static_cast<int32_t>(outSlot);
            auto curOut = uOutBf_[outSlot * kH];
            WaitFlag<HardEvent::MTE3_V>(evOut);
            Cast(curOut, uAcc_, RoundMode::CAST_RINT, nElems);
            SetFlag<HardEvent::V_MTE3>(evOut); WaitFlag<HardEvent::V_MTE3>(evOut);
            DataCopy(wsActGm_[static_cast<uint64_t>(r0) * kInterEp2], curOut, nElems);
            SetFlag<HardEvent::MTE3_V>(evOut);
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
            outSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 2 EP=2: w2 [128, 2048, 512] / [128, 512, 2048] =====================
    __aicore__ inline void RunStage2AicEp2()
    {
        constexpr uint32_t kN2Sub    = 128U;
        constexpr uint32_t kN2Shift  = 4U;
        constexpr uint32_t kN2Mask   = 15U;
        constexpr uint32_t kN2Chunks = 16U;
        constexpr uint32_t kA1S2Str  = kMPad * kInterEp2; // 8192 bf16 = 16 KB per aL1 slot
        const uint32_t totalTasks = nMTiles_ * kN2Chunks;
        const uint32_t base = totalTasks / td_.numAic;
        const uint32_t rem  = totalTasks % td_.numAic;
        const uint32_t tStart = cid_ * base + (cid_ < rem ? cid_ : rem);
        const uint32_t tCnt   = base + (cid_ < rem ? 1U : 0U);
        if (tCnt == 0U) return;

        SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); SetFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        SetFlag<HardEvent::M_MTE1>(EV_L0_0);     SetFlag<HardEvent::M_MTE1>(EV_L0_1);
        SetFlag<HardEvent::FIX_M>(EV_CL0_0);     SetFlag<HardEvent::FIX_M>(EV_CL0_1);

        {
            const uint32_t mt0 = tStart >> kN2Shift;
            const uint32_t nb0 = tStart & kN2Mask;
            const uint32_t u0  = mtExpU_[mt0];
            const uint32_t off0 = actExpOff_[u0] + mtM0_[mt0];
            WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0);
            CopyGmNdToL1Nz(aL1_[0], wsActGm_[static_cast<uint64_t>(off0) * kInterEp2],
                           mtMc_[mt0], kMPad, kInterEp2);
            SetFlag<HardEvent::MTE2_MTE1>(EV_AL1_0);
            WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0);
            PrefetchW2Tile_Ep2(bL1_[0], actExpId_[u0], nb0);
            SetFlag<HardEvent::MTE2_MTE1>(EV_BL1_0);
        }

        uint32_t aSlot = 0U, cSlot = 0U, prevMt = 0xFFFFFFFFU;
        for (uint32_t ti = 0U; ti < tCnt; ++ti) {
            const uint32_t bSlot = ti & 1U;
            const int32_t evB = (bSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
            const int32_t evA = (aSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
            const uint32_t task = tStart + ti;
            const uint32_t mt = task >> kN2Shift;
            const uint32_t nb = task & kN2Mask;
            const uint32_t u  = mtExpU_[mt];
            const uint32_t off = actExpOff_[u] + mtM0_[mt];
            const uint32_t mc  = mtMc_[mt];
            const bool firstOfMt = (ti == 0U) || (mt != prevMt);
            const bool lastOfMt  = (ti + 1U == tCnt) || (((task + 1U) >> kN2Shift) != mt);
            prevMt = mt;

            if (ti + 1U < tCnt) {
                const uint32_t nbSlot = 1U - bSlot;
                const int32_t evNB = (nbSlot == 0U) ? EV_BL1_0 : EV_BL1_1;
                const uint32_t nTask = task + 1U;
                const uint32_t nMt = nTask >> kN2Shift;
                const uint32_t nNb = nTask & kN2Mask;
                const uint32_t nU  = mtExpU_[nMt];
                WaitFlag<HardEvent::MTE1_MTE2>(evNB);
                PrefetchW2Tile_Ep2(bL1_[nbSlot * kBSlotElems], actExpId_[nU], nNb);
                SetFlag<HardEvent::MTE2_MTE1>(evNB);
                if (nMt != mt) {
                    const uint32_t naSlot = 1U - aSlot;
                    const int32_t evNA = (naSlot == 0U) ? EV_AL1_0 : EV_AL1_1;
                    const uint32_t nOff = actExpOff_[nU] + mtM0_[nMt];
                    WaitFlag<HardEvent::MTE1_MTE2>(evNA);
                    CopyGmNdToL1Nz(aL1_[naSlot * kA1S2Str],
                                   wsActGm_[static_cast<uint64_t>(nOff) * kInterEp2],
                                   mtMc_[nMt], kMPad, kInterEp2);
                    SetFlag<HardEvent::MTE2_MTE1>(evNA);
                }
            }

            if (firstOfMt) WaitFlag<HardEvent::MTE2_MTE1>(evA);
            WaitFlag<HardEvent::MTE2_MTE1>(evB);

            const auto curAL1 = aL1_[aSlot * kA1S2Str];
            const auto curBL1 = bL1_[bSlot * kBSlotElems];
            const int32_t evC = (cSlot == 0U) ? EV_CL0_0 : EV_CL0_1;
            const auto curCL0 = cL0_[cSlot * kC0SlotStr];
            WaitFlag<HardEvent::FIX_M>(evC);

            // K = 512 -> 4 sub-steps of kSub=128 with static 2-slot L0A/L0B ping-pong
            for (uint32_t ks = 0U; ks < 4U; ks += 2U) {
                WaitFlag<HardEvent::M_MTE1>(EV_L0_0);
                LoadA16x128(aL0_[0], curAL1, ks * 8U);
                LoadB128xN_Ep2(bL0_[0], curBL1, ks * 8U, kInterEp2, kN2Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_0);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_0);
                MmadParams mp0; mp0.m = kMPad; mp0.n = kN2Sub; mp0.k = kKSub;
                mp0.cmatrixInitVal = (ks == 0U); mp0.cmatrixSource = false;
                Mmad(curCL0, aL0_[0], bL0_[0], mp0);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_0);

                WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
                LoadA16x128(aL0_[kA0SlotStr], curAL1, (ks + 1U) * 8U);
                LoadB128xN_Ep2(bL0_[kB0SlotStr], curBL1, (ks + 1U) * 8U, kInterEp2, kN2Sub);
                SetFlag<HardEvent::MTE1_M>(EV_L0_1);
                WaitFlag<HardEvent::MTE1_M>(EV_L0_1);
                MmadParams mp1; mp1.m = kMPad; mp1.n = kN2Sub; mp1.k = kKSub;
                mp1.cmatrixInitVal = false; mp1.cmatrixSource = false;
                Mmad(curCL0, aL0_[kA0SlotStr], bL0_[kB0SlotStr], mp1);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(EV_L0_1);
            }
            SetFlag<HardEvent::MTE1_MTE2>(evB);
            if (lastOfMt) SetFlag<HardEvent::MTE1_MTE2>(evA);

            SetFlag<HardEvent::M_FIX>(evC);
            WaitFlag<HardEvent::M_FIX>(evC);
            FixpipeParamsV220 fp;
            fp.nSize = kN2Sub; fp.mSize = static_cast<uint16_t>(mc);
            fp.srcStride = kMPad; fp.dstStride = kH; fp.ndNum = 1U;
            Fixpipe(wsG2Gm_[static_cast<uint64_t>(off) * kH + nb * kN2Sub],
                    curCL0, fp);
            SetFlag<HardEvent::FIX_M>(evC);
            cSlot ^= 1U;
            if (lastOfMt) aSlot ^= 1U;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_BL1_1);
        WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_0); WaitFlag<HardEvent::MTE1_MTE2>(EV_AL1_1);
        WaitFlag<HardEvent::M_MTE1>(EV_L0_0);     WaitFlag<HardEvent::M_MTE1>(EV_L0_1);
        WaitFlag<HardEvent::FIX_M>(EV_CL0_0);     WaitFlag<HardEvent::FIX_M>(EV_CL0_1);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 3 EP=2: Sparse Combine (skips remote experts) + SharedGate =====================
    __aicore__ inline void RunStage3CombineAivEp2()
    {
        const uint32_t nAiv = td_.numAic * 2U;
        const uint32_t chunksH = td_.chunksH;
        const uint32_t hLen = kH / chunksH;
        const uint32_t totalTasks = T_ * chunksH;
        if (aivIdx_ >= totalTasks) return;
        const uint32_t base = totalTasks / nAiv;
        const uint32_t rem  = totalTasks % nAiv;
        const uint32_t taskStart = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        const uint32_t taskCnt   = base + (aivIdx_ < rem ? 1U : 0U);
        if (taskCnt == 0U) return;

        const uint32_t mAlign = (M_ + 15U) & ~15U;
        DataCopyExtParams wgtCp(1U, M_ * sizeof(bfloat16_t), 0U, 0U, 0U);
        DataCopyPadExtParams<bfloat16_t> wgtPad(true, 0U, static_cast<uint8_t>(mAlign - M_), static_cast<bfloat16_t>(0));
        DataCopyPad(uProbBf_, wgtGm_, wgtCp, wgtPad);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        Cast(uProbF_, uProbBf_, RoundMode::CAST_NONE, mAlign);
        PipeBarrier<PIPE_V>();
        if (hasSharedGate_) {
            DataCopy(uBf0_, gwGm_, kH);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            Cast(uGateW_, uBf0_, RoundMode::CAST_NONE, kH);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);

        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        uint32_t outSlot = 0U;
        uint32_t cachedGateTok = 0xFFFFFFFFU;
        float cachedGScale = 1.0f;

        for (uint32_t ti = 0U; ti < taskCnt; ++ti) {
            const uint32_t task = taskStart + ti;
            const uint32_t t = task / chunksH;
            const uint32_t hOff = (task % chunksH) * hLen;

            if (hasSharedGate_ && t != cachedGateTok) {
                SetFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(3);
                DataCopy(uBf0_, hidGm_[static_cast<uint64_t>(t) * kH], kH);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                Cast(uTmp0_, uBf0_, RoundMode::CAST_NONE, kH);
                PipeBarrier<PIPE_V>();
                Mul(uTmp0_, uTmp0_, uGateW_, kH);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(uWork_[64], uTmp0_, uWork_, kH);
                PipeBarrier<PIPE_V>();
                Muls(uWork_[64], uWork_[64], -1.0f, 8);
                PipeBarrier<PIPE_V>();
                Exp(uWork_[64], uWork_[64], 8);
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
                cachedGScale = 1.0f / (1.0f + uWork_.GetValue(64));
                cachedGateTok = t;
            }

            uint64_t rows[kTopK];
            float ws[kTopK];
            uint32_t nLoc = 0U;
            for (uint32_t k = 0; k < kTopK; ++k) {
                uint16_t sortedPos = origToSorted_[t * kTopK + k];
                if (sortedPos != 0xFFFFU) {
                    rows[nLoc] = static_cast<uint64_t>(sortedPos);
                    ws[nLoc]   = uProbF_.GetValue(t * kTopK + k);
                    ++nLoc;
                }
            }

            if (nLoc == 0U) {
                if (hasShared_) {
                    DataCopy(uBf1_, shGm_[static_cast<uint64_t>(t) * kH + hOff], hLen);
                    SetFlag<HardEvent::MTE2_V>(2); WaitFlag<HardEvent::MTE2_V>(2);
                    Cast(uAcc_, uBf1_, RoundMode::CAST_NONE, hLen);
                    SetFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(2);
                    PipeBarrier<PIPE_V>();
                    if (hasSharedGate_) {
                        Muls(uAcc_, uAcc_, cachedGScale, hLen);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Duplicate(uAcc_, 0.0f, hLen);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(uTmp0_, wsG2Gm_[rows[0] * kH + hOff], hLen);
                SetFlag<HardEvent::MTE2_V>(0);
                for (uint32_t k = 0; k < nLoc; ++k) {
                    const uint32_t s = k & 1U;
                    const int32_t evS = static_cast<int32_t>(s);
                    if (k + 1U < nLoc) {
                        const uint32_t ns = 1U - s;
                        const int32_t evN = static_cast<int32_t>(ns);
                        WaitFlag<HardEvent::V_MTE2>(evN);
                        DataCopy((ns == 0U) ? uTmp0_ : uTmp1_, wsG2Gm_[rows[k + 1U] * kH + hOff], hLen);
                        SetFlag<HardEvent::MTE2_V>(evN);
                    } else if (hasShared_) {
                        DataCopy(uBf1_, shGm_[static_cast<uint64_t>(t) * kH + hOff], hLen);
                        SetFlag<HardEvent::MTE2_V>(2);
                    }
                    WaitFlag<HardEvent::MTE2_V>(evS);
                    auto cur = (s == 0U) ? uTmp0_ : uTmp1_;
                    if (k == 0U) Muls(uAcc_, cur, ws[0], hLen);
                    else         Axpy(uAcc_, cur, ws[k], hLen);
                    SetFlag<HardEvent::V_MTE2>(evS);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
                if (hasShared_) {
                    WaitFlag<HardEvent::MTE2_V>(2);
                    Cast(uTmp0_, uBf1_, RoundMode::CAST_NONE, hLen);
                    SetFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(2);
                    PipeBarrier<PIPE_V>();
                    if (hasSharedGate_) Axpy(uAcc_, uTmp0_, cachedGScale, hLen);
                    else                Add(uAcc_, uAcc_, uTmp0_, hLen);
                    PipeBarrier<PIPE_V>();
                }
            }

            const int32_t evOut = static_cast<int32_t>(outSlot);
            auto curOut = uOutBf_[outSlot * kH];
            WaitFlag<HardEvent::MTE3_V>(evOut);
            Cast(curOut, uAcc_, RoundMode::CAST_RINT, hLen);
            SetFlag<HardEvent::V_MTE3>(evOut); WaitFlag<HardEvent::V_MTE3>(evOut);
            DataCopy(outGm_[static_cast<uint64_t>(t) * kH + hOff], curOut, hLen);
            SetFlag<HardEvent::MTE3_V>(evOut);
            outSlot ^= 1U;
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    XllmFusedMoeDecodeTilingData td_;
    uint32_t T_ = 0U, M_ = 0U, cid_ = 0U, aivIdx_ = 0U;
    int32_t epStart_ = 0, epEnd_ = 128;
    bool hasShared_ = false, hasSharedGate_ = false;
    uint32_t nAct_ = 0U, actTotal_ = 0U, nMTiles_ = 0U;
    uint16_t actExpId_[kNumExpertsEp2], actExpOff_[kNumExpertsEp2], actExpCnt_[kNumExpertsEp2];
    uint8_t  sortedTok_[kMaxM], mtMc_[kMaxMTilesEp2];
    uint16_t origToSorted_[kMaxM], mtExpU_[kMaxMTilesEp2], mtM0_[kMaxMTilesEp2];
    TPipe pipe_;
    TBuf<TPosition::A1> aL1Buf_; TBuf<TPosition::B1> bL1Buf_;
    TBuf<TPosition::A2> aL0Buf_; TBuf<TPosition::B2> bL0Buf_; TBuf<TPosition::CO1> cL0Buf_;
    LocalTensor<bfloat16_t> aL1_, bL1_, aL0_, bL0_;
    LocalTensor<float> cL0_;
    TBuf<TPosition::VECCALC> uAccBuf_, uTmp0Buf_, uTmp1Buf_, uGateWBuf_;
    TBuf<TPosition::VECCALC> uBf0Buf_, uBf1Buf_, uOutBfBuf_, uWorkBuf_, uProbBfBuf_, uProbFBuf_;
    LocalTensor<float> uAcc_, uTmp0_, uTmp1_, uGateW_, uWork_, uProbF_;
    LocalTensor<bfloat16_t> uBf0_, uBf1_, uOutBf_, uProbBf_;
    GlobalTensor<bfloat16_t> hidGm_, wgtGm_, w13Gm_, w2Gm_, shGm_, gwGm_, outGm_;
    GlobalTensor<int32_t> idsGm_;
    GlobalTensor<float> wsG1Gm_, wsG2Gm_;
    GlobalTensor<bfloat16_t> wsActGm_;
};

} // namespace

extern "C" __global__ __aicore__ void xllm_fused_moe_decode(
    GM_ADDR hidden_states, GM_ADDR topk_ids, GM_ADDR topk_weights,
    GM_ADDR w13, GM_ADDR w2, GM_ADDR shared_out, GM_ADDR shared_gate_w,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    PrefetchICache8();
    REGISTER_TILING_DEFAULT(XllmFusedMoeDecodeTilingData);
    GET_TILING_DATA(td, tiling);
    if (td.numTokens == 0U) return;

    if (TILING_KEY_IS(4)) {
        XllmFusedMoeDecodeKernelEp2<Ep2WeightLayout::kNzNn> op4;
        op4.Init(hidden_states, topk_ids, topk_weights, w13, w2,
                 shared_out, shared_gate_w, out, workspace, td);
        op4.Process();
    } else if (TILING_KEY_IS(3)) {
        XllmFusedMoeDecodeKernelEp2<Ep2WeightLayout::kNdNt> op3;
        op3.Init(hidden_states, topk_ids, topk_weights, w13, w2,
                 shared_out, shared_gate_w, out, workspace, td);
        op3.Process();
    } else if (TILING_KEY_IS(2)) {
        XllmFusedMoeDecodeKernelEp2<Ep2WeightLayout::kNzNt> op2;
        op2.Init(hidden_states, topk_ids, topk_weights, w13, w2,
                 shared_out, shared_gate_w, out, workspace, td);
        op2.Process();
    } else if (TILING_KEY_IS(1)) {
        XllmFusedMoeDecodeKernelEp1 op1;
        op1.Init(hidden_states, topk_ids, topk_weights, w13, w2,
                 shared_out, shared_gate_w, out, workspace, td);
        op1.Process();
    }
}
