#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "cascade_flash_decode_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t HEAD_DIM   = 256;
constexpr uint32_t BLK_SIZE   = 128;
constexpr uint32_t SUPER_BN   = 256; // 2 consecutive KV blocks fused per CrossCore/Softmax/wsO step!
constexpr uint32_t GQA_H      = 8;

// FFTS Cross-Core flags (0..7; never collide with AscendC system flags 11..14)
constexpr uint16_t FL_S_RDY_0  = 0;
constexpr uint16_t FL_S_RDY_1  = 1;
constexpr uint16_t FL_P_RDY_0  = 2;
constexpr uint16_t FL_P_RDY_1  = 3;
constexpr uint16_t FL_O_RDY_0  = 4;
constexpr uint16_t FL_O_RDY_1  = 5;
constexpr uint16_t FL_O_DONE_0 = 6;
constexpr uint16_t FL_O_DONE_1 = 7;

template <HardEvent EV>
__aicore__ inline void SetFlagConst(uint32_t id) {
    if (id == 0U)      SetFlag<EV>(0);
    else if (id == 1U) SetFlag<EV>(1);
    else if (id == 2U) SetFlag<EV>(2);
    else if (id == 3U) SetFlag<EV>(3);
    else if (id == 4U) SetFlag<EV>(4);
    else if (id == 5U) SetFlag<EV>(5);
    else if (id == 6U) SetFlag<EV>(6);
    else               SetFlag<EV>(7);
}

template <HardEvent EV>
__aicore__ inline void WaitFlagConst(uint32_t id) {
    if (id == 0U)      WaitFlag<EV>(0);
    else if (id == 1U) WaitFlag<EV>(1);
    else if (id == 2U) WaitFlag<EV>(2);
    else if (id == 3U) WaitFlag<EV>(3);
    else if (id == 4U) WaitFlag<EV>(4);
    else if (id == 5U) WaitFlag<EV>(5);
    else if (id == 6U) WaitFlag<EV>(6);
    else               WaitFlag<EV>(7);
}

template <uint32_t T_MAX_BM, uint32_t T_MAX_GROUP_QT, uint32_t T_KV_RING, uint32_t T_P_UB_SLOTS>
class CascadeFlashDecodeV9Kernel {
public:
    static constexpr uint32_t MAX_BM         = T_MAX_BM;
    static constexpr uint32_t MAX_SUB_M      = T_MAX_BM / 2U;
    static constexpr uint32_t MAX_GROUP_QT   = T_MAX_GROUP_QT;
    static constexpr uint32_t KV_RING        = T_KV_RING;
    static constexpr uint32_t P_UB_SLOTS     = T_P_UB_SLOTS;
    static constexpr uint32_t L0C_SLOT_ELEMS = T_MAX_BM * BLK_SIZE;
    static constexpr uint32_t A0_SLOT_ELEMS  = T_MAX_BM * 128U;
    static constexpr uint32_t B0_SLOT_ELEMS  = 128U * 128U;

    __aicore__ inline CascadeFlashDecodeV9Kernel() {}

    __aicore__ inline void Init(
        GM_ADDR query, GM_ADDR kCache, GM_ADDR vCache,
        GM_ADDR blockTable, GM_ADDR seqLens, GM_ADDR gate, GM_ADDR out,
        GM_ADDR userWs, const CascadeFlashDecodeTilingData& td)
    {
        td_ = td;
        if ASCEND_IS_AIC {
            cid_  = GetBlockIdx();
            vid_  = 0U;
            vcid_ = cid_ * 2U;
        } else {
            vcid_ = GetBlockIdx();
            cid_  = vcid_ >> 1;
            vid_  = vcid_ & 1U;
        }

        qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query));
        kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kCache));
        vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vCache));
        btGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
        slGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqLens));
        if (td_.hasGate != 0U && gate != nullptr) {
            gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
        } else {
            td_.hasGate = 0U;
        }
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));

        oPartGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs + td_.offOPart));
        mPartGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs + td_.offMPart));
        lPartGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs + td_.offLPart));
        wsSGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs + td_.offWsS));
        wsPGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(userWs + td_.offWsP));
        wsOGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs + td_.offWsO));
        wsMetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWs + td_.offWsMeta));

        wsSStride_ = static_cast<uint64_t>(td_.s1BM) * SUPER_BN;
        wsPStride_ = static_cast<uint64_t>(td_.s1BM) * SUPER_BN;
        wsOStride_ = static_cast<uint64_t>(td_.s1BM) * HEAD_DIM;

        if ASCEND_IS_AIC {
            // L1 Budget (<= 512 KB):
            //   Key1 <32,2,3,2>: Q=32KB + K3=192KB + V3=192KB + P1=16KB = 432 KB <= 512 KB
            //   Key2 <64,2,3,2>: Q=64KB + K3=192KB + V3=192KB + P1=32KB = 480 KB <= 512 KB
            pipe_.InitBuffer(qL1Buf_, MAX_GROUP_QT * MAX_BM * HEAD_DIM * sizeof(bfloat16_t));
            pipe_.InitBuffer(kL1Buf_, KV_RING * BLK_SIZE * HEAD_DIM * sizeof(bfloat16_t));
            pipe_.InitBuffer(vL1Buf_, KV_RING * BLK_SIZE * HEAD_DIM * sizeof(bfloat16_t));
            pipe_.InitBuffer(pL1Buf_, MAX_BM * SUPER_BN * sizeof(bfloat16_t));
            pipe_.InitBuffer(aL0Buf_, 2U * A0_SLOT_ELEMS * sizeof(bfloat16_t));
            pipe_.InitBuffer(bL0Buf_, 2U * B0_SLOT_ELEMS * sizeof(bfloat16_t));
            pipe_.InitBuffer(cL0Buf_, 2U * L0C_SLOT_ELEMS * sizeof(float));

            qL1_ = qL1Buf_.Get<bfloat16_t>();
            kL1_ = kL1Buf_.Get<bfloat16_t>();
            vL1_ = vL1Buf_.Get<bfloat16_t>();
            pL1_ = pL1Buf_.Get<bfloat16_t>();
            aL0_ = aL0Buf_.Get<bfloat16_t>();
            bL0_ = bL0Buf_.Get<bfloat16_t>();
            cL0_ = cL0Buf_.Get<float>();
        }
        if ASCEND_IS_AIV {
            // UB Budget (<= 192 KB):
            //   Key1 <32,2,3,2> (MAX_SUB_M=16): oAcc=32KB + sBuf=16KB + pBuf=16KB + red=4KB + brc=0.5KB + vec=4KB =  72.5 KB
            //   Key2 <64,2,3,2> (MAX_SUB_M=32): oAcc=64KB + sBuf=32KB + pBuf=32KB + red=4KB + brc=1.0KB + vec=4KB = 137.0 KB
            pipe_.InitBuffer(oAccBuf_, MAX_GROUP_QT * MAX_SUB_M * HEAD_DIM * sizeof(float));
            pipe_.InitBuffer(sBuf_,    MAX_SUB_M * SUPER_BN * sizeof(float));
            pipe_.InitBuffer(pBuf_,    P_UB_SLOTS * MAX_SUB_M * SUPER_BN * sizeof(bfloat16_t));
            pipe_.InitBuffer(redBuf_,  1024U * sizeof(float));
            pipe_.InitBuffer(brcBuf_,  MAX_SUB_M * 8U * sizeof(float));
            pipe_.InitBuffer(vecBuf_,  16U * 64U * sizeof(float));

            oAcc_  = oAccBuf_.Get<float>();
            sUb_   = sBuf_.Get<float>();
            pUb_   = pBuf_.Get<bfloat16_t>();
            redUb_ = redBuf_.Get<float>();
            brcUb_ = brcBuf_.Get<float>();
            vecUb_ = vecBuf_.Get<float>();
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            RecvMetaAic();
            RunStage1Aic();
            RunStage2Aic();
            return;
        }
        if ASCEND_IS_AIV {
            BuildMetaAiv();
            RunStage1Aiv();
            RunStage2Aiv();
            SyncAll<true>();
            RunStage3Aiv();
            return;
        }
    }

private:
    __aicore__ inline uint64_t SafePageOff(int32_t rawBlk) const
    {
        constexpr uint64_t KV_SLOT_ELEMS = static_cast<uint64_t>(BLK_SIZE) * HEAD_DIM;
        if (rawBlk < 0 || static_cast<uint32_t>(rawBlk) >= td_.numKvBlocks) {
            return 0ULL;
        }
        return static_cast<uint64_t>(rawBlk) * KV_SLOT_ELEMS;
    }

    // ===================== v9 Fast UB Meta Builder + CrossCore Handoff =====================
    // Eliminates ~2,000 uncoalesced scalar btGm_.GetValue() GM reads across 72 cores at B=64!
    // Uses bounded DataCopyPad into 32B-aligned UB slices (zero GM over-read for any odd btStride/slOff!)
    __aicore__ inline void CopyBtSliceAligned(
        const LocalTensor<int32_t>& dstUb,
        uint32_t dstOff,
        uint32_t rowIdx,
        uint32_t colOff,
        uint32_t wantLen,
        uint32_t& outShift)
    {
        const uint64_t elemOff = static_cast<uint64_t>(rowIdx) * td_.btStride + colOff;
        outShift = 0U;
        const uint32_t rem8 = wantLen & 7U;
        const uint8_t rightPad = (rem8 == 0U) ? 0U : static_cast<uint8_t>(8U - rem8);
        DataCopyExtParams copyParams{1U, static_cast<uint32_t>(wantLen * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{rightPad > 0U, 0U, rightPad, 0};
        DataCopyPad(dstUb[dstOff], btGm_[elemOff], copyParams, padParams);
    }

    __aicore__ inline void ComputeEffTailSplits(uint32_t maxTailBlks)
    {
        if (td_.bAct == 1U) {
            effTailSplits_ = td_.tailSplits;
            return;
        }
        uint32_t cap = td_.tailSplits;
        if (maxTailBlks == 0U) {
            effTailSplits_ = 1U;
            return;
        }
        uint32_t maxUseful = (maxTailBlks >= 4U) ? (maxTailBlks / 4U) : 1U;
        if (cap > maxUseful) cap = maxUseful;
        if (cap < 1U) cap = 1U;

        uint32_t bestS = 1U;
        uint32_t bestScore = 0U;
        for (uint32_t s = 1U; s <= cap; ++s) {
            uint32_t tasks = nGrp_ * s;
            uint32_t waves = (tasks + td_.numAic - 1U) / td_.numAic;
            uint32_t eff = (tasks * 1000U) / (waves * td_.numAic);
            uint32_t score = eff * 10U - waves;
            if (score > bestScore) {
                bestScore = score;
                bestS = s;
            }
        }
        effTailSplits_ = bestS;
    }

    __aicore__ inline void FoldMinMax384(
        const LocalTensor<int32_t>& srcMin,
        const LocalTensor<int32_t>& srcMax,
        const LocalTensor<int32_t>& vRed0,
        const LocalTensor<int32_t>& vRed1,
        int32_t& outMin,
        int32_t& outMax) const
    {
        Min(vRed0[0], srcMin[0], srcMin[192], 192);
        Max(vRed1[0], srcMax[0], srcMax[192], 192);
        PipeBarrier<PIPE_V>();
        Min(vRed0[0], vRed0[0], vRed0[128], 64);
        Max(vRed1[0], vRed1[0], vRed1[128], 64);
        PipeBarrier<PIPE_V>();
        Min(vRed0[0], vRed0[0], vRed0[64], 64);
        Max(vRed1[0], vRed1[0], vRed1[64], 64);
        PipeBarrier<PIPE_V>();
        Min(vRed0[0], vRed0[0], vRed0[32], 32);
        Max(vRed1[0], vRed1[0], vRed1[32], 32);
        PipeBarrier<PIPE_V>();
        Min(vRed0[0], vRed0[0], vRed0[16], 16);
        Max(vRed1[0], vRed1[0], vRed1[16], 16);
        PipeBarrier<PIPE_V>();
        Min(vRed0[0], vRed0[0], vRed0[8], 8);
        Max(vRed1[0], vRed1[0], vRed1[8], 8);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        int32_t mn = vRed0.GetValue(0);
        int32_t mx = vRed1.GetValue(0);
        for (uint32_t r = 1U; r < 8U; ++r) {
            int32_t a = vRed0.GetValue(r);
            int32_t b = vRed1.GetValue(r);
            if (a < mn) mn = a;
            if (b > mx) mx = b;
        }
        outMin = mn;
        outMax = mx;
    }

    __aicore__ inline void BuildMetaAiv()
    {
        LocalTensor<int32_t> ubInt = sBuf_.Get<int32_t>(); // >= 4096 int32 (16KB in Key1, 32KB in Key2)

        // 1. Load sls_[0..bAct-1] via bounded DataCopyPad (zero GM over-read) and clamp to [0, btStride*BLK_SIZE]
        const int32_t maxSl = static_cast<int32_t>(td_.btStride * BLK_SIZE);
        const uint64_t slSpan64 = (td_.bAct > 1U)
                                      ? (static_cast<uint64_t>(td_.bAct - 1U) * td_.slStride + 1ULL)
                                      : 1ULL;
        if (slSpan64 <= 4096ULL) {
            DataCopyExtParams slCopyParams{1U, static_cast<uint32_t>(slSpan64 * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> slPadParams{false, 0U, 0U, 0};
            DataCopyPad(ubInt[0], slGm_[td_.slOff], slCopyParams, slPadParams);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t i = 0U; i < td_.bAct; ++i) {
                int32_t sl = ubInt.GetValue(i * td_.slStride);
                if (sl < 0) sl = 0;
                if (sl > maxSl) sl = maxSl;
                sls_[i] = sl;
            }
            SetFlag<HardEvent::S_MTE2>(0);
            WaitFlag<HardEvent::S_MTE2>(0);
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        } else {
            for (uint32_t i = 0U; i < td_.bAct; ++i) {
                int32_t sl = slGm_.GetValue(static_cast<uint64_t>(td_.slOff) + static_cast<uint64_t>(i) * td_.slStride);
                if (sl < 0) sl = 0;
                if (sl > maxSl) sl = maxSl;
                sls_[i] = sl;
            }
        }

        // 2. Vectorized (PIPE_V) UB-chunked active block validation (B03) + exact common prefix scan (B04)!
        //    - Eliminates ~92K scalar UB GetValue() stalls/layer at B=128/32K while preserving 100% exact
        //      B03 invalid-page clamping and B04 non-monotonic block_table common-prefix semantics.
        //    - Reuses oAccBuf_ (>=32 KB, idle during BuildMetaAiv) for vector Min/Max/Diff scratch (9.2 KB).
        uint32_t rowEndBlks[128];
        uint32_t maxEndBlk = 0U;
        for (uint32_t i = 0U; i < td_.bAct; ++i) {
            uint32_t eb = (sls_[i] > 0) ? ((static_cast<uint32_t>(sls_[i]) + BLK_SIZE - 1U) / BLK_SIZE) : 0U;
            rowEndBlks[i] = eb;
            if (eb > maxEndBlk) maxEndBlk = eb;
        }

        constexpr uint32_t kUbMaxPrefix = 384U; // 6 * 64 int32s (256B-aligned)
        constexpr uint32_t kRowSlot     = 384U; // DataCopyPad sets outShift=0 -> exact 384-int32 slot
        constexpr uint32_t kChunkRows   = 7U;   // (1 + 7) * 384 = 3,072 <= 4,096 (Key1 sBuf_)
        LocalTensor<int32_t> oInt  = oAccBuf_.Get<int32_t>();
        LocalTensor<int32_t> vMin  = oInt[0];
        LocalTensor<int32_t> vMax  = oInt[kRowSlot];
        LocalTensor<int32_t> vDiff = oInt[2U * kRowSlot];
        LocalTensor<int32_t> vDMin = oInt[3U * kRowSlot];
        LocalTensor<int32_t> vDMax = oInt[4U * kRowSlot];
        LocalTensor<int32_t> vRed0 = oInt[5U * kRowSlot];
        LocalTensor<int32_t> vRed1 = oInt[6U * kRowSlot];

        uint32_t prefixLimit = maxEndBlk;
        const bool canVecDiff = (td_.numKvBlocks <= 0x3FFFFFFFU);

        for (uint32_t blkBase = 0U; blkBase < maxEndBlk; blkBase += kUbMaxPrefix) {
            const uint32_t remAll = maxEndBlk - blkBase;
            const uint32_t chunkCap = (remAll < kUbMaxPrefix) ? remAll : kUbMaxPrefix;

            uint32_t sh0 = 0U;
            uint32_t row0Len = 0U;
            if (rowEndBlks[0] > blkBase) {
                uint32_t r0Rem = rowEndBlks[0] - blkBase;
                row0Len = (r0Rem < chunkCap) ? r0Rem : chunkCap;
                Duplicate<int32_t>(ubInt[0], 0, kRowSlot);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                CopyBtSliceAligned(ubInt, 0U, 0U, blkBase, row0Len, sh0);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                int32_t r0Min = 0;
                int32_t r0Max = 0;
                FoldMinMax384(ubInt[0], ubInt[0], vRed0, vRed1, r0Min, r0Max);
                if (r0Min < 0 || static_cast<uint32_t>(r0Max) >= td_.numKvBlocks) {
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t k = 0U; k < row0Len; ++k) {
                        int32_t blkId = ubInt.GetValue(sh0 + k);
                        if (blkId < 0 || static_cast<uint32_t>(blkId) >= td_.numKvBlocks) {
                            uint32_t validBlks = blkBase + k;
                            rowEndBlks[0] = validBlks;
                            int32_t newSl = static_cast<int32_t>(validBlks * BLK_SIZE);
                            if (sls_[0] > newSl) sls_[0] = newSl;
                            row0Len = k;
                            break;
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
            }
            const uint32_t row0Full = (sls_[0] > 0) ? (static_cast<uint32_t>(sls_[0]) / BLK_SIZE) : 0U;
            if (row0Full < prefixLimit) prefixLimit = row0Full;

            for (uint32_t bStart = 1U; bStart < td_.bAct; bStart += kChunkRows) {
                uint32_t cnt = td_.bAct - bStart;
                if (cnt > kChunkRows) cnt = kChunkRows;
                uint32_t shs[kChunkRows];
                uint32_t lens[kChunkRows];
                bool anyLoad = false;
                for (uint32_t j = 0U; j < cnt; ++j) {
                    uint32_t b = bStart + j;
                    if (rowEndBlks[b] > blkBase) {
                        uint32_t rRem = rowEndBlks[b] - blkBase;
                        lens[j] = (rRem < chunkCap) ? rRem : chunkCap;
                        anyLoad = true;
                    } else {
                        lens[j] = 0U;
                    }
                    shs[j] = 0U;
                }
                if (!anyLoad) {
                    for (uint32_t j = 0U; j < cnt; ++j) {
                        uint32_t b = bStart + j;
                        const uint32_t bFull = (sls_[b] > 0) ? (static_cast<uint32_t>(sls_[b]) / BLK_SIZE) : 0U;
                        if (bFull < prefixLimit) prefixLimit = bFull;
                    }
                    continue;
                }

                // Zero chunk slots in PIPE_V (unused tails stay 0, which is valid [0, numKvBlocks)), then load via MTE2.
                Duplicate<int32_t>(ubInt[kRowSlot], 0, cnt * kRowSlot);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                for (uint32_t j = 0U; j < cnt; ++j) {
                    if (lens[j] > 0U) {
                        CopyBtSliceAligned(ubInt, (1U + j) * kRowSlot, bStart + j, blkBase, lens[j], shs[j]);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);

                // Vector B03 check: fold Min/Max across all cnt rows simultaneously (~18 vector ops).
                Min(vMin[0], ubInt[kRowSlot], ubInt[kRowSlot], kRowSlot);
                Max(vMax[0], ubInt[kRowSlot], ubInt[kRowSlot], kRowSlot);
                PipeBarrier<PIPE_V>();
                for (uint32_t j = 1U; j < cnt; ++j) {
                    const uint32_t rOff = (1U + j) * kRowSlot;
                    Min(vMin[0], vMin[0], ubInt[rOff], kRowSlot);
                    Max(vMax[0], vMax[0], ubInt[rOff], kRowSlot);
                    PipeBarrier<PIPE_V>();
                }
                int32_t cMin = 0;
                int32_t cMax = 0;
                FoldMinMax384(vMin, vMax, vRed0, vRed1, cMin, cMax);

                // Slow scalar B03 clamp ONLY when an invalid block ID actually exists in this chunk!
                if (cMin < 0 || static_cast<uint32_t>(cMax) >= td_.numKvBlocks) {
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t j = 0U; j < cnt; ++j) {
                        uint32_t b = bStart + j;
                        uint32_t curLen = lens[j];
                        const uint32_t rBase = (1U + j) * kRowSlot + shs[j];
                        for (uint32_t k = 0U; k < curLen; ++k) {
                            int32_t blkId = ubInt.GetValue(rBase + k);
                            if (blkId < 0 || static_cast<uint32_t>(blkId) >= td_.numKvBlocks) {
                                uint32_t validBlks = blkBase + k;
                                rowEndBlks[b] = validBlks;
                                int32_t newSl = static_cast<int32_t>(validBlks * BLK_SIZE);
                                if (sls_[b] > newSl) sls_[b] = newSl;
                                lens[j] = k;
                                break;
                            }
                        }
                    }
                }

                // Tighten prefixLimit by every row's valid full-block count first.
                uint32_t minChunkLen = row0Len;
                for (uint32_t j = 0U; j < cnt; ++j) {
                    uint32_t b = bStart + j;
                    const uint32_t bFull = (sls_[b] > 0) ? (static_cast<uint32_t>(sls_[b]) / BLK_SIZE) : 0U;
                    if (bFull < prefixLimit) prefixLimit = bFull;
                    if (lens[j] < minChunkLen) minChunkLen = lens[j];
                }

                // Vector B04 exact common prefix check across all cnt rows against row0!
                if (prefixLimit > blkBase && minChunkLen > 0U) {
                    uint32_t cmpEnd = prefixLimit - blkBase;
                    if (cmpEnd > minChunkLen) cmpEnd = minChunkLen;
                    if (cmpEnd > 0U) {
                        if (canVecDiff) {
                            SetFlag<HardEvent::S_V>(0);
                            WaitFlag<HardEvent::S_V>(0);
                            Duplicate<int32_t>(vDMin[0], 0, kRowSlot);
                            Duplicate<int32_t>(vDMax[0], 0, kRowSlot);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t j = 0U; j < cnt; ++j) {
                                Sub(vDiff[0], ubInt[(1U + j) * kRowSlot], ubInt[0], cmpEnd);
                                PipeBarrier<PIPE_V>();
                                Min(vDMin[0], vDMin[0], vDiff[0], cmpEnd);
                                Max(vDMax[0], vDMax[0], vDiff[0], cmpEnd);
                                PipeBarrier<PIPE_V>();
                            }
                            int32_t dMin = 0;
                            int32_t dMax = 0;
                            FoldMinMax384(vDMin, vDMax, vRed0, vRed1, dMin, dMax);
                            if (dMin != 0 || dMax != 0) {
                                // Only executes when prefixLimit actually shrinks (at most once per shared-prefix batch!).
                                for (uint32_t k = 0U; k < cmpEnd; ++k) {
                                    if (vDMin.GetValue(k) != 0 || vDMax.GetValue(k) != 0) {
                                        prefixLimit = blkBase + k;
                                        break;
                                    }
                                }
                            }
                        } else {
                            for (uint32_t j = 0U; j < cnt && prefixLimit > blkBase; ++j) {
                                uint32_t curEnd = prefixLimit - blkBase;
                                if (curEnd > minChunkLen) curEnd = minChunkLen;
                                const uint32_t rBase = (1U + j) * kRowSlot + shs[j];
                                for (uint32_t k = 0U; k < curEnd; ++k) {
                                    if (ubInt.GetValue(rBase + k) != ubInt.GetValue(sh0 + k)) {
                                        prefixLimit = blkBase + k;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
            }
            PipeBarrier<PIPE_ALL>();
        }

        int32_t minSl = sls_[0];
        maxEndBlk = 0U;
        for (uint32_t i = 0U; i < td_.bAct; ++i) {
            if (sls_[i] < minSl) minSl = sls_[i];
            if (rowEndBlks[i] > maxEndBlk) maxEndBlk = rowEndBlks[i];
        }
        if (minSl < static_cast<int32_t>(BLK_SIZE)) {
            commonBlks_ = 0U;
        } else {
            uint32_t maxFullBlks = static_cast<uint32_t>(minSl) / BLK_SIZE;
            commonBlks_ = (td_.bAct <= 1U) ? maxFullBlks : ((prefixLimit < maxFullBlks) ? prefixLimit : maxFullBlks);
        }

        // 3. BuildTailGroups in UB (zero GM scalar thrashing!)
        uint32_t maxTailBlks = (maxEndBlk > commonBlks_) ? (maxEndBlk - commonBlks_) : 0U;
        if (td_.bAct == 1U) {
            nGrp_ = 1U;
            grpStart_[0]  = 0U;
            grpSize_[0]   = 1U;
            grpEndBlk_[0] = maxEndBlk;
            effTailSplits_ = td_.tailSplits;
        } else if (maxTailBlks == 0U) {
            nGrp_ = td_.bAct;
            for (uint32_t b = 0U; b < td_.bAct; ++b) {
                grpStart_[b]  = b;
                grpSize_[b]   = 1U;
                grpEndBlk_[b] = commonBlks_;
            }
            effTailSplits_ = 1U;
        } else if (maxTailBlks <= 48U && (td_.bAct <= 64U || MAX_SUB_M >= 32U)) {
            // Fast path: ALL <=128 rows' tail block_tables fit in sUb_ simultaneously!
            // 64 rows * 64 int32s = 16 KB (Key1 16KB); 128 rows * 64 int32s = 32 KB (Key2 32KB)!
            constexpr uint32_t kTailSlot = 64U;
            uint32_t shs[128];
            uint32_t endBlks[128];
            for (uint32_t b = 0U; b < td_.bAct; ++b) {
                int32_t sl = sls_[b];
                uint32_t eb = (sl > 0) ? ((static_cast<uint32_t>(sl) + BLK_SIZE - 1U) / BLK_SIZE) : 0U;
                endBlks[b] = eb;
                uint32_t tLen = (eb > commonBlks_) ? (eb - commonBlks_) : 0U;
                if (tLen > 0U) {
                    CopyBtSliceAligned(ubInt, b * kTailSlot, b, commonBlks_, tLen, shs[b]);
                } else {
                    shs[b] = 0U;
                }
            }
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);

            nGrp_ = 0U;
            uint32_t b = 0U;
            constexpr uint32_t maxG = 4U;
            while (b < td_.bAct) {
                uint32_t endBlk0 = endBlks[b];
                uint32_t tail0   = (endBlk0 > commonBlks_) ? (endBlk0 - commonBlks_) : 0U;
                uint32_t gSize   = 1U;
                uint32_t base0   = b * kTailSlot + shs[b];
                int32_t firstT0  = (tail0 > 0U) ? ubInt.GetValue(base0) : -1;
                while (gSize < maxG && (b + gSize) < td_.bAct && tail0 > 0U) {
                    uint32_t b2 = b + gSize;
                    if (endBlks[b2] != endBlk0) break;
                    uint32_t base2 = b2 * kTailSlot + shs[b2];
                    if (ubInt.GetValue(base2) != firstT0) break;
                    bool same = true;
                    for (uint32_t k = 1U; k < tail0; ++k) {
                        if (ubInt.GetValue(base0 + k) != ubInt.GetValue(base2 + k)) {
                            same = false;
                            break;
                        }
                    }
                    if (!same) break;
                    ++gSize;
                }
                grpStart_[nGrp_]  = b;
                grpSize_[nGrp_]   = gSize;
                grpEndBlk_[nGrp_] = endBlk0;
                ++nGrp_;
                b += gSize;
            }
            ComputeEffTailSplits(maxTailBlks);
        } else {
            // Fallback for very long unshared tail (>48 blocks = >6,144 unshared tokens)
            nGrp_ = 0U;
            uint32_t b = 0U;
            constexpr uint32_t maxG = 4U;
            while (b < td_.bAct) {
                int32_t sl0 = sls_[b];
                uint32_t endBlk0 = (sl0 > 0) ? ((static_cast<uint32_t>(sl0) + BLK_SIZE - 1U) / BLK_SIZE) : 0U;
                uint32_t tail0 = (endBlk0 > commonBlks_) ? (endBlk0 - commonBlks_) : 0U;
                uint32_t gSize = 1U;
                uint64_t row0 = static_cast<uint64_t>(b) * td_.btStride;
                int32_t firstT0 = (tail0 > 0U) ? btGm_.GetValue(row0 + commonBlks_) : -1;
                while (gSize < maxG && (b + gSize) < td_.bAct && tail0 > 0U) {
                    uint32_t b2 = b + gSize;
                    int32_t sl2 = sls_[b2];
                    uint32_t endBlk2 = (sl2 > 0) ? ((static_cast<uint32_t>(sl2) + BLK_SIZE - 1U) / BLK_SIZE) : 0U;
                    if (endBlk2 != endBlk0) break;
                    uint64_t row2 = static_cast<uint64_t>(b2) * td_.btStride;
                    if (btGm_.GetValue(row2 + commonBlks_) != firstT0) break;
                    bool same = true;
                    for (uint32_t k = commonBlks_ + 1U; k < endBlk0; ++k) {
                        if (btGm_.GetValue(row0 + k) != btGm_.GetValue(row2 + k)) {
                            same = false;
                            break;
                        }
                    }
                    if (!same) break;
                    ++gSize;
                }
                grpStart_[nGrp_]  = b;
                grpSize_[nGrp_]   = gSize;
                grpEndBlk_[nGrp_] = endBlk0;
                ++nGrp_;
                b += gSize;
            }
            ComputeEffTailSplits(maxTailBlks);
        }

        // 4. vid_==0 writes compact meta (<= 387 int32s for B<=128) to wsMetaGm_[cid_ * 512], both AIVs signal AIC!
        if (vid_ == 0U) {
            ubInt.SetValue(0, static_cast<int32_t>(commonBlks_));
            ubInt.SetValue(1, static_cast<int32_t>(nGrp_));
            ubInt.SetValue(2, static_cast<int32_t>(effTailSplits_));
            for (uint32_t g = 0U; g < nGrp_; ++g) {
                ubInt.SetValue(3U + g * 3U + 0U, static_cast<int32_t>(grpStart_[g]));
                ubInt.SetValue(3U + g * 3U + 1U, static_cast<int32_t>(grpSize_[g]));
                ubInt.SetValue(3U + g * 3U + 2U, static_cast<int32_t>(grpEndBlk_[g]));
            }
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            const uint32_t metaCopyN = (3U + nGrp_ * 3U + 7U) & ~7U;
            DataCopy(wsMetaGm_[static_cast<uint64_t>(cid_) * 512ULL], ubInt[0], metaCopyN);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(FL_P_RDY_0);
    }

    __aicore__ inline void RecvMetaAic()
    {
        CrossCoreWaitFlag(FL_P_RDY_0);
        const uint64_t mBase = static_cast<uint64_t>(cid_) * 512ULL;
        commonBlks_    = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 0U));
        nGrp_          = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 1U));
        effTailSplits_ = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 2U));
        for (uint32_t g = 0U; g < nGrp_; ++g) {
            grpStart_[g]  = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 3U + g * 3U + 0U));
            grpSize_[g]   = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 3U + g * 3U + 1U));
            grpEndBlk_[g] = static_cast<uint32_t>(wsMetaGm_.GetValue(mBase + 3U + g * 3U + 2U));
        }
    }

    // ===================== AIC Helpers (Unchanged Proven v8 Cube Pipeline) =====================
    __aicore__ inline void CopyGmNdToL1Nz(
        const LocalTensor<bfloat16_t>& dstL1,
        const GlobalTensor<bfloat16_t>& srcGm,
        uint32_t rowsAct, uint32_t rowsAlign, uint32_t cols)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = rowsAct;
        p.dValue = cols;
        p.srcDValue = cols;
        p.dstNzC0Stride = rowsAlign;
        p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzMatrixStride = 0;
        DataCopy(dstL1, srcGm, p);
    }

    __aicore__ inline void LoadA3D(
        const LocalTensor<bfloat16_t>& dstL0A,
        const LocalTensor<bfloat16_t>& srcL1,
        uint32_t M, uint32_t K)
    {
        LoadData3DParamsV2<bfloat16_t> p;
        p.l1H = M / 16U;
        p.l1W = 16U;
        p.padList[0] = 0; p.padList[1] = 0; p.padList[2] = 0; p.padList[3] = 255;
        p.mExtension = M;
        p.kExtension = K;
        p.mStartPt = 0;
        p.kStartPt = 0;
        p.strideW = 1; p.strideH = 1;
        p.filterW = 1; p.filterH = 1;
        p.filterSizeW = false; p.filterSizeH = false;
        p.dilationFilterW = 1; p.dilationFilterH = 1;
        p.enTranspose = 0;
        p.fMatrixCtrl = 0;
        p.channelSize = K;
        LoadData(dstL0A, srcL1, p);
    }

    __aicore__ inline void LoadB2DNoTrans(
        const LocalTensor<bfloat16_t>& dstL0B,
        const LocalTensor<bfloat16_t>& srcL1,
        uint32_t N, uint32_t K)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = static_cast<uint8_t>((N / 16U) * (K / 16U));
        p.srcStride = 1;
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(dstL0B, srcL1, p);
    }

    __aicore__ inline void LoadB3DTrans(
        const LocalTensor<bfloat16_t>& dstL0B,
        const LocalTensor<bfloat16_t>& srcL1,
        uint32_t K, uint32_t N)
    {
        LoadData3DParamsV2<bfloat16_t> p;
        p.l1H = K / 16U;
        p.l1W = 16U;
        p.padList[0] = 0; p.padList[1] = 0; p.padList[2] = 0; p.padList[3] = 255;
        p.mExtension = K;
        p.kExtension = N;
        p.mStartPt = 0;
        p.kStartPt = 0;
        p.strideW = 1; p.strideH = 1;
        p.filterW = 1; p.filterH = 1;
        p.filterSizeW = false; p.filterSizeH = false;
        p.dilationFilterW = 1; p.dilationFilterH = 1;
        p.enTranspose = 1;
        p.fMatrixCtrl = 0;
        p.channelSize = N;
        LoadData(dstL0B, srcL1, p);
    }

    __aicore__ inline void CubeMatmulQK(
        const LocalTensor<bfloat16_t>& qTileL1,
        const LocalTensor<bfloat16_t>& kSlotL1,
        const GlobalTensor<float>& dstSGm,
        uint32_t M,
        uint32_t dstStrideCols,
        bool releaseK,
        uint32_t evK)
    {
        LoadA3D(aL0_[0], qTileL1[0], M, 128U);
        LoadB2DNoTrans(bL0_[0], kSlotL1[0], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(0);

        LoadA3D(aL0_[A0_SLOT_ELEMS], qTileL1[M * 128U], M, 128U);
        LoadB2DNoTrans(bL0_[B0_SLOT_ELEMS], kSlotL1[128U * 128U], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(1);

        if (releaseK) {
            SetFlagConst<HardEvent::MTE1_MTE2>(evK);
        }

        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams mp0;
        mp0.m = M; mp0.n = 128U; mp0.k = 128U;
        mp0.cmatrixInitVal = true;
        mp0.cmatrixSource = false;
        Mmad(cL0_[0], aL0_[0], bL0_[0], mp0);
        PipeBarrier<PIPE_M>();

        WaitFlag<HardEvent::MTE1_M>(1);
        MmadParams mp1;
        mp1.m = M; mp1.n = 128U; mp1.k = 128U;
        mp1.cmatrixInitVal = false;
        mp1.cmatrixSource = false;
        Mmad(cL0_[0], aL0_[A0_SLOT_ELEMS], bL0_[B0_SLOT_ELEMS], mp1);
        PipeBarrier<PIPE_M>();

        SetFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 fp;
        fp.nSize = 128U;
        fp.mSize = M;
        fp.srcStride = M;
        fp.dstStride = dstStrideCols;
        fp.ndNum = 1U;
        Fixpipe(dstSGm, cL0_[0], fp);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
    }

    __aicore__ inline void CubeMatmulPVSuper(
        const LocalTensor<bfloat16_t>& pL1Super,
        const LocalTensor<bfloat16_t>& v0L1,
        const LocalTensor<bfloat16_t>& v1L1,
        const GlobalTensor<float>& dstOGm,
        uint32_t M,
        bool hasB1,
        bool releaseV0, uint32_t evV0,
        bool releaseV1, uint32_t evV1)
    {
        MmadParams mpInit;
        mpInit.m = M; mpInit.n = 128U; mpInit.k = 128U;
        mpInit.cmatrixInitVal = true;
        mpInit.cmatrixSource = false;

        FixpipeParamsV220 fp;
        fp.nSize = 128U;
        fp.mSize = M;
        fp.srcStride = M;
        fp.dstStride = HEAD_DIM;
        fp.ndNum = 1U;

        if (!hasB1) {
            LoadA3D(aL0_[0], pL1Super[0], M, 128U);
            LoadB3DTrans(bL0_[0], v0L1[0], 128U, 128U);
            SetFlag<HardEvent::MTE1_M>(0);

            LoadB3DTrans(bL0_[B0_SLOT_ELEMS], v0L1[128U * 128U], 128U, 128U);
            SetFlag<HardEvent::MTE1_M>(1);

            if (releaseV0) { SetFlagConst<HardEvent::MTE1_MTE2>(evV0); }

            WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(cL0_[0], aL0_[0], bL0_[0], mpInit);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            Fixpipe(dstOGm[0], cL0_[0], fp);

            WaitFlag<HardEvent::MTE1_M>(1);
            Mmad(cL0_[L0C_SLOT_ELEMS], aL0_[0], bL0_[B0_SLOT_ELEMS], mpInit);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(0);
            PipeBarrier<PIPE_MTE1>();
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            Fixpipe(dstOGm[128U], cL0_[L0C_SLOT_ELEMS], fp);
            SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_MTE1>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0);
            return;
        }

        MmadParams mpAcc;
        mpAcc.m = M; mpAcc.n = 128U; mpAcc.k = 128U;
        mpAcc.cmatrixInitVal = false;
        mpAcc.cmatrixSource = false;

        LoadA3D(aL0_[0], pL1Super[0], M, 128U);
        LoadB3DTrans(bL0_[0], v0L1[0], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(0);

        LoadA3D(aL0_[A0_SLOT_ELEMS], pL1Super[M * 128U], M, 128U);
        LoadB3DTrans(bL0_[B0_SLOT_ELEMS], v1L1[0], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(1);

        WaitFlag<HardEvent::MTE1_M>(0);
        Mmad(cL0_[0], aL0_[0], bL0_[0], mpInit);
        PipeBarrier<PIPE_M>();

        WaitFlag<HardEvent::MTE1_M>(1);
        Mmad(cL0_[0], aL0_[A0_SLOT_ELEMS], bL0_[B0_SLOT_ELEMS], mpAcc);
        PipeBarrier<PIPE_M>();

        SetFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe(dstOGm[0], cL0_[0], fp);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);

        LoadB3DTrans(bL0_[0], v0L1[128U * 128U], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(0);

        LoadB3DTrans(bL0_[B0_SLOT_ELEMS], v1L1[128U * 128U], 128U, 128U);
        SetFlag<HardEvent::MTE1_M>(1);

        if (releaseV0) { SetFlagConst<HardEvent::MTE1_MTE2>(evV0); }
        if (releaseV1) { SetFlagConst<HardEvent::MTE1_MTE2>(evV1); }

        WaitFlag<HardEvent::MTE1_M>(0);
        Mmad(cL0_[0], aL0_[0], bL0_[0], mpInit);
        PipeBarrier<PIPE_M>();

        WaitFlag<HardEvent::MTE1_M>(1);
        Mmad(cL0_[0], aL0_[A0_SLOT_ELEMS], bL0_[B0_SLOT_ELEMS], mpAcc);
        PipeBarrier<PIPE_M>();

        SetFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        PipeBarrier<PIPE_MTE1>();
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe(dstOGm[128U], cL0_[0], fp);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
    }

    __aicore__ inline void SignalSRdy(uint32_t pp) {
        if (pp == 0U) CrossCoreSetFlag<0x2, PIPE_FIX>(FL_S_RDY_0);
        else          CrossCoreSetFlag<0x2, PIPE_FIX>(FL_S_RDY_1);
    }
    __aicore__ inline void WaitPRdy(uint32_t pp) {
        if (pp == 0U) CrossCoreWaitFlag(FL_P_RDY_0);
        else          CrossCoreWaitFlag(FL_P_RDY_1);
    }
    __aicore__ inline void SignalORdy(uint32_t pp) {
        if (pp == 0U) CrossCoreSetFlag<0x2, PIPE_FIX>(FL_O_RDY_0);
        else          CrossCoreSetFlag<0x2, PIPE_FIX>(FL_O_RDY_1);
    }
    __aicore__ inline void WaitODone(uint32_t pp) {
        if (pp == 0U) CrossCoreWaitFlag(FL_O_DONE_0);
        else          CrossCoreWaitFlag(FL_O_DONE_1);
    }

    __aicore__ inline uint32_t RingSlot(uint32_t idx) const {
        if constexpr (KV_RING == 2U) return idx & 1U;
        else                         return idx % KV_RING;
    }

    __aicore__ inline void IssueSuperQK(
        uint64_t btBase, uint32_t blkStart, uint32_t blkCnt,
        uint32_t sb, uint32_t qt, uint32_t nQt, uint32_t BM,
        uint64_t wsSDstOff, uint32_t pp)
    {
        constexpr uint32_t KV_SLOT_ELEMS = BLK_SIZE * HEAD_DIM;
        const uint32_t b0 = sb * 2U;
        const bool hasB1 = (b0 + 1U < blkCnt);
        const uint32_t dstStride = hasB1 ? SUPER_BN : BLK_SIZE;
        const uint32_t s0 = RingSlot(b0);

        if (qt == 0U) {
            WaitFlagConst<HardEvent::MTE2_MTE1>(s0);
        }
        const bool relK0 = (qt == nQt - 1U && b0 + KV_RING < blkCnt);
        CubeMatmulQK(
            qL1_[qt * BM * HEAD_DIM],
            kL1_[s0 * KV_SLOT_ELEMS],
            wsSGm_[wsSDstOff],
            BM, dstStride, relK0, s0);
        if (relK0) {
            WaitFlagConst<HardEvent::MTE1_MTE2>(s0);
            uint64_t pNext = SafePageOff(btGm_.GetValue(btBase + blkStart + b0 + KV_RING));
            CopyGmNdToL1Nz(kL1_[s0 * KV_SLOT_ELEMS], kGm_[pNext], BLK_SIZE, BLK_SIZE, HEAD_DIM);
            SetFlagConst<HardEvent::MTE2_MTE1>(s0);
        }

        if (hasB1) {
            const uint32_t b1 = b0 + 1U;
            const uint32_t s1 = RingSlot(b1);
            if (qt == 0U) {
                WaitFlagConst<HardEvent::MTE2_MTE1>(s1);
            }
            const bool relK1 = (qt == nQt - 1U && b1 + KV_RING < blkCnt);
            CubeMatmulQK(
                qL1_[qt * BM * HEAD_DIM],
                kL1_[s1 * KV_SLOT_ELEMS],
                wsSGm_[wsSDstOff + BLK_SIZE],
                BM, SUPER_BN, relK1, s1);
            if (relK1) {
                WaitFlagConst<HardEvent::MTE1_MTE2>(s1);
                uint64_t pNext = SafePageOff(btGm_.GetValue(btBase + blkStart + b1 + KV_RING));
                CopyGmNdToL1Nz(kL1_[s1 * KV_SLOT_ELEMS], kGm_[pNext], BLK_SIZE, BLK_SIZE, HEAD_DIM);
                SetFlagConst<HardEvent::MTE2_MTE1>(s1);
            }
        }
        SignalSRdy(pp);
    }

    __aicore__ inline void RunAicKvLoop(
        uint32_t btRow, uint32_t blkStart, uint32_t blkCnt, uint32_t nQt, uint32_t BM)
    {
        uint64_t wsSBase = static_cast<uint64_t>(cid_) * 2ULL * wsSStride_;
        uint64_t wsPBase = static_cast<uint64_t>(cid_) * 2ULL * wsPStride_;
        uint64_t wsOBase = static_cast<uint64_t>(cid_) * 2ULL * wsOStride_;
        uint64_t btBase  = static_cast<uint64_t>(btRow) * td_.btStride;

        const uint32_t numSuper   = (blkCnt + 1U) >> 1;
        const uint32_t totalSteps = numSuper * nQt;
        constexpr uint32_t KV_SLOT_ELEMS = BLK_SIZE * HEAD_DIM;

        uint32_t primeCnt = (blkCnt < KV_RING) ? blkCnt : KV_RING;
        for (uint32_t i = 0U; i < primeCnt; ++i) {
            uint64_t pOff = SafePageOff(btGm_.GetValue(btBase + blkStart + i));
            CopyGmNdToL1Nz(kL1_[i * KV_SLOT_ELEMS], kGm_[pOff], BLK_SIZE, BLK_SIZE, HEAD_DIM);
            SetFlagConst<HardEvent::MTE2_MTE1>(i);
            CopyGmNdToL1Nz(vL1_[i * KV_SLOT_ELEMS], vGm_[pOff], BLK_SIZE, BLK_SIZE, HEAD_DIM);
            SetFlagConst<HardEvent::MTE2_MTE1>(3U + i);
        }

        IssueSuperQK(btBase, blkStart, blkCnt, 0U, 0U, nQt, BM, wsSBase, 0U);

        for (uint32_t step = 0U; step < totalSteps; ++step) {
            const uint32_t pp = step & 1U;
            const uint32_t sb = step / nQt;
            const uint32_t qt = step - sb * nQt;

            const uint32_t next = step + 1U;
            if (next < totalSteps) {
                const uint32_t ppN = next & 1U;
                const uint32_t sbN = next / nQt;
                const uint32_t qtN = next - sbN * nQt;
                IssueSuperQK(btBase, blkStart, blkCnt, sbN, qtN, nQt, BM, wsSBase + ppN * wsSStride_, ppN);
            }

            const uint32_t b0 = sb * 2U;
            const bool hasB1 = (b0 + 1U < blkCnt);
            const uint32_t curBN = hasB1 ? SUPER_BN : BLK_SIZE;

            WaitPRdy(pp);
            CopyGmNdToL1Nz(pL1_, wsPGm_[wsPBase + pp * wsPStride_], BM, BM, curBN);
            SetFlag<HardEvent::MTE2_MTE1>(6);
            WaitFlag<HardEvent::MTE2_MTE1>(6);

            const uint32_t s0 = RingSlot(b0);
            const uint32_t evV0 = 3U + s0;
            if (qt == 0U) {
                WaitFlagConst<HardEvent::MTE2_MTE1>(evV0);
            }
            uint32_t s1 = 0U;
            uint32_t evV1 = 3U;
            if (hasB1) {
                s1 = RingSlot(b0 + 1U);
                evV1 = 3U + s1;
                if (qt == 0U) {
                    WaitFlagConst<HardEvent::MTE2_MTE1>(evV1);
                }
            }

            if (step >= 2U) {
                WaitODone(pp);
            }
            const bool relV0 = (qt == nQt - 1U && b0 + KV_RING < blkCnt);
            const bool relV1 = (hasB1 && qt == nQt - 1U && (b0 + 1U) + KV_RING < blkCnt);

            CubeMatmulPVSuper(
                pL1_,
                vL1_[s0 * KV_SLOT_ELEMS],
                vL1_[s1 * KV_SLOT_ELEMS],
                wsOGm_[wsOBase + pp * wsOStride_],
                BM, hasB1,
                relV0, evV0, relV1, evV1);
            SignalORdy(pp);

            if (relV0) {
                WaitFlagConst<HardEvent::MTE1_MTE2>(evV0);
                uint64_t pNext0 = SafePageOff(btGm_.GetValue(btBase + blkStart + b0 + KV_RING));
                CopyGmNdToL1Nz(vL1_[s0 * KV_SLOT_ELEMS], vGm_[pNext0], BLK_SIZE, BLK_SIZE, HEAD_DIM);
                SetFlagConst<HardEvent::MTE2_MTE1>(evV0);
            }
            if (relV1) {
                WaitFlagConst<HardEvent::MTE1_MTE2>(evV1);
                uint64_t pNext1 = SafePageOff(btGm_.GetValue(btBase + blkStart + b0 + 1U + KV_RING));
                CopyGmNdToL1Nz(vL1_[s1 * KV_SLOT_ELEMS], vGm_[pNext1], BLK_SIZE, BLK_SIZE, HEAD_DIM);
                SetFlagConst<HardEvent::MTE2_MTE1>(evV1);
            }
        }

        if (totalSteps >= 2U) WaitODone((totalSteps - 2U) & 1U);
        if (totalSteps >= 1U) WaitODone((totalSteps - 1U) & 1U);
        PipeBarrier<PIPE_ALL>();
    }

    // ===================== Stage 1: v9 2D Split-Q x Split-KV! =====================
    __aicore__ inline void RunStage1Aic()
    {
        if (cid_ >= td_.s1QGroups * td_.s1KvSplits) return;
        const uint32_t qGrp    = cid_ / td_.s1KvSplits;
        const uint32_t kvSplit = cid_ % td_.s1KvSplits;
        const uint32_t gStart  = qGrp * td_.s1GroupTiles;
        if (gStart >= td_.s1NumTiles) return;

        const uint32_t base     = commonBlks_ / td_.s1KvSplits;
        const uint32_t rem      = commonBlks_ % td_.s1KvSplits;
        const uint32_t blkStart = kvSplit * base + (kvSplit < rem ? kvSplit : rem);
        const uint32_t blkCnt   = base + (kvSplit < rem ? 1U : 0U);
        if (blkCnt == 0U) return;

        const uint32_t mAct = td_.bAct * GQA_H;
        const uint32_t BM   = td_.s1BM;
        uint32_t nQt = td_.s1NumTiles - gStart;
        if (nQt > td_.s1GroupTiles) nQt = td_.s1GroupTiles;

        for (uint32_t qt = 0U; qt < nQt; ++qt) {
            uint32_t rowStart = (gStart + qt) * BM;
            uint32_t rowAct   = mAct - rowStart;
            if (rowAct > BM) rowAct = BM;
            CopyGmNdToL1Nz(
                qL1_[qt * BM * HEAD_DIM],
                qGm_[static_cast<uint64_t>(rowStart) * HEAD_DIM],
                rowAct, BM, HEAD_DIM);
        }
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        RunAicKvLoop(0U, blkStart, blkCnt, nQt, BM);
    }

    __aicore__ inline void RunStage2Aic()
    {
        uint32_t totalTasks = nGrp_ * effTailSplits_;
        for (uint32_t task = cid_; task < totalTasks; task += td_.numAic) {
            uint32_t g  = task / effTailSplits_;
            uint32_t ls = task - g * effTailSplits_;
            uint32_t b0 = grpStart_[g];
            uint32_t gSize = grpSize_[g];
            uint32_t nblkG = grpEndBlk_[g];
            if (nblkG <= commonBlks_) continue;

            uint32_t tailBlks = nblkG - commonBlks_;
            uint32_t tBase = tailBlks / effTailSplits_;
            uint32_t tRem  = tailBlks % effTailSplits_;
            uint32_t myStart = commonBlks_ + ls * tBase + (ls < tRem ? ls : tRem);
            uint32_t myCnt   = tBase + (ls < tRem ? 1U : 0U);
            if (myCnt == 0U) continue;

            uint32_t mActG = gSize * GQA_H;
            uint32_t bmG   = (gSize <= 2U) ? 16U : 32U;

            CopyGmNdToL1Nz(
                qL1_[0],
                qGm_[static_cast<uint64_t>(b0) * GQA_H * HEAD_DIM],
                mActG, bmG, HEAD_DIM);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            RunAicKvLoop(b0, myStart, myCnt, 1U, bmG);
        }
    }

    // ===================== AIV Helpers =====================
    __aicore__ inline void WaitSRdy(uint32_t pp) {
        if (pp == 0U) CrossCoreWaitFlag(FL_S_RDY_0);
        else          CrossCoreWaitFlag(FL_S_RDY_1);
    }
    __aicore__ inline void SignalPRdy(uint32_t pp) {
        if (pp == 0U) CrossCoreSetFlag<0x2, PIPE_MTE3>(FL_P_RDY_0);
        else          CrossCoreSetFlag<0x2, PIPE_MTE3>(FL_P_RDY_1);
    }
    __aicore__ inline void WaitORdy(uint32_t pp) {
        if (pp == 0U) CrossCoreWaitFlag(FL_O_RDY_0);
        else          CrossCoreWaitFlag(FL_O_RDY_1);
    }
    __aicore__ inline void SignalODone(uint32_t pp) {
        if (pp == 0U) CrossCoreSetFlag<0x2, PIPE_MTE2>(FL_O_DONE_0);
        else          CrossCoreSetFlag<0x2, PIPE_MTE2>(FL_O_DONE_1);
    }

    __aicore__ inline LocalTensor<float> MAcc(uint32_t qt) { return vecUb_[qt * 64U]; }
    __aicore__ inline LocalTensor<float> LAcc(uint32_t qt) { return vecUb_[(4U + qt) * 64U]; }
    __aicore__ inline LocalTensor<float> MCur()  { return vecUb_[8U * 64U]; }
    __aicore__ inline LocalTensor<float> MNew()  { return vecUb_[9U * 64U]; }
    __aicore__ inline LocalTensor<float> LCur()  { return vecUb_[10U * 64U]; }
    __aicore__ inline LocalTensor<float> Alpha() { return vecUb_[11U * 64U]; }
    __aicore__ inline LocalTensor<float> MMax()  { return vecUb_[12U * 64U]; }
    __aicore__ inline LocalTensor<float> LTot()  { return vecUb_[13U * 64U]; }

    __aicore__ inline void MaskRowsRange(uint32_t rowBegin, uint32_t numRows, uint32_t validToks, uint32_t curBN)
    {
        if (validToks >= curBN) return;
        uint32_t tailAlign = (validToks + 7U) & ~7U;
        if (tailAlign > validToks) {
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
            for (uint32_t r = rowBegin; r < rowBegin + numRows; ++r) {
                for (uint32_t t = validToks; t < tailAlign; ++t) {
                    sUb_.SetValue(r * curBN + t, -1e30f);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }
        if (tailAlign < curBN) {
            uint32_t remCols = curBN - tailAlign;
            for (uint32_t r = rowBegin; r < rowBegin + numRows; ++r) {
                Duplicate(sUb_[r * curBN + tailAlign], -1e30f, remCols);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void AivStepOnlineSoftmaxAndAccum(
        uint32_t qt, uint32_t pp, uint32_t subM, uint32_t curBN,
        uint32_t validToks0, uint32_t validToks1,
        uint64_t wsSMyOff, uint64_t wsPMyOff, uint64_t wsOMyOff,
        bool* pUbBusy)
    {
        auto mAcc  = MAcc(qt);
        auto lAcc  = LAcc(qt);
        auto mCur  = MCur();
        auto mNew  = MNew();
        auto lCur  = LCur();
        auto alpha = Alpha();
        auto oTile = oAcc_[qt * MAX_SUB_M * HEAD_DIM];
        const uint32_t pSlot = (P_UB_SLOTS == 2U) ? pp : 0U;
        auto pBufCur = pUb_[pSlot * MAX_SUB_M * SUPER_BN];

        const uint32_t sElems = subM * curBN;
        const uint32_t oElems = subM * HEAD_DIM;
        const uint32_t vecM   = (subM < 8U) ? 8U : subM;
        const uint8_t  brcRep = static_cast<uint8_t>(vecM / 8U);

        WaitSRdy(pp);
        DataCopy(sUb_, wsSGm_[wsSMyOff], sElems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        Muls(sUb_, sUb_, td_.scale, sElems);
        PipeBarrier<PIPE_V>();

        if (validToks0 < curBN) {
            MaskRowsRange(0U, (subM < GQA_H) ? subM : GQA_H, validToks0, curBN);
        }
        if (subM >= 16U && validToks1 < curBN) {
            MaskRowsRange(GQA_H, GQA_H, validToks1, curBN);
        }

        if (curBN == SUPER_BN) {
            BlockReduceMax(redUb_, sUb_, static_cast<int32_t>(subM * 4U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(mCur, redUb_, 32, static_cast<int32_t>(subM), 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
        } else {
            BlockReduceMax(redUb_, sUb_, static_cast<int32_t>(subM * 2U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(mCur, redUb_, 16, static_cast<int32_t>(subM), 1, 1, 2, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
        }

        Max(mNew, mAcc, mCur, vecM);
        PipeBarrier<PIPE_V>();
        Sub(alpha, mAcc, mNew, vecM);
        PipeBarrier<PIPE_V>();
        Exp(alpha, alpha, vecM);
        PipeBarrier<PIPE_V>();

        Brcb(brcUb_, mNew, brcRep, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        if (curBN == SUPER_BN) {
            BinaryRepeatParams subRp(1, 1, 0, 32, 32, 1);
            Sub(sUb_[0],   sUb_[0],   brcUb_, 64, static_cast<uint8_t>(subM), subRp);
            Sub(sUb_[64],  sUb_[64],  brcUb_, 64, static_cast<uint8_t>(subM), subRp);
            Sub(sUb_[128], sUb_[128], brcUb_, 64, static_cast<uint8_t>(subM), subRp);
            Sub(sUb_[192], sUb_[192], brcUb_, 64, static_cast<uint8_t>(subM), subRp);
        } else {
            BinaryRepeatParams subRp(1, 1, 0, 16, 16, 1);
            Sub(sUb_[0],  sUb_[0],  brcUb_, 64, static_cast<uint8_t>(subM), subRp);
            Sub(sUb_[64], sUb_[64], brcUb_, 64, static_cast<uint8_t>(subM), subRp);
        }
        PipeBarrier<PIPE_V>();
        Exp(sUb_, sUb_, sElems);
        PipeBarrier<PIPE_V>();

        if (pUbBusy[pSlot]) {
            WaitFlagConst<HardEvent::MTE3_V>(pSlot);
            pUbBusy[pSlot] = false;
        }
        Cast(pBufCur, sUb_, RoundMode::CAST_RINT, sElems);
        SetFlagConst<HardEvent::V_MTE3>(pSlot);
        WaitFlagConst<HardEvent::V_MTE3>(pSlot);
        DataCopy(wsPGm_[wsPMyOff], pBufCur, sElems);
        SignalPRdy(pp);
        SetFlagConst<HardEvent::MTE3_V>(pSlot);
        pUbBusy[pSlot] = true;

        if (curBN == SUPER_BN) {
            BlockReduceSum(redUb_, sUb_, static_cast<int32_t>(subM * 4U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(lCur, redUb_, 32, static_cast<int32_t>(subM), 1, 1, 4);
            PipeBarrier<PIPE_V>();
        } else {
            BlockReduceSum(redUb_, sUb_, static_cast<int32_t>(subM * 2U), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(lCur, redUb_, 16, static_cast<int32_t>(subM), 1, 1, 2);
            PipeBarrier<PIPE_V>();
        }
        // Release sUb_ from PIPE_V before MTE2 overwrites sUb_ with wsOGm_ below (overlapped with oTile scaling)
        SetFlag<HardEvent::V_MTE2>(1);

        Mul(lAcc, lAcc, alpha, vecM);
        PipeBarrier<PIPE_V>();
        Add(lAcc, lAcc, lCur, vecM);
        DataCopy(mAcc, mNew, vecM);
        PipeBarrier<PIPE_V>();

        Brcb(brcUb_, alpha, brcRep, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams mulRp(1, 1, 0, 32, 32, 1);
        Mul(oTile[0],   oTile[0],   brcUb_, 64, static_cast<uint8_t>(subM), mulRp);
        Mul(oTile[64],  oTile[64],  brcUb_, 64, static_cast<uint8_t>(subM), mulRp);
        Mul(oTile[128], oTile[128], brcUb_, 64, static_cast<uint8_t>(subM), mulRp);
        Mul(oTile[192], oTile[192], brcUb_, 64, static_cast<uint8_t>(subM), mulRp);
        PipeBarrier<PIPE_V>();

        WaitORdy(pp);
        WaitFlag<HardEvent::V_MTE2>(1);
        DataCopy(sUb_, wsOGm_[wsOMyOff], oElems);
        SignalODone(pp);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Add(oTile, oTile, sUb_, oElems);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
    }

    __aicore__ inline void StoreMLHalfGroups(
        uint32_t splitIdx, uint32_t rowOff, uint32_t validRows,
        const LocalTensor<float>& mSrc, const LocalTensor<float>& lSrc)
    {
        const uint32_t numHg = validRows >> 2;
        const uint32_t hgBase = rowOff >> 2;
        const uint64_t splitMLOff = static_cast<uint64_t>(splitIdx) * td_.mSlotStride;
        auto mPack = MMax();
        auto lPack = LTot();

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t k = 0U; k < numHg; ++k) {
            for (uint32_t j = 0U; j < 4U; ++j) {
                mPack.SetValue(k * 8U + j, mSrc.GetValue(k * 4U + j));
                lPack.SetValue(k * 8U + j, lSrc.GetValue(k * 4U + j));
            }
            for (uint32_t j = 4U; j < 8U; ++j) {
                mPack.SetValue(k * 8U + j, -1e30f);
                lPack.SetValue(k * 8U + j, 0.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(mPartGm_[splitMLOff + static_cast<uint64_t>(hgBase) * 8U], mPack, numHg * 8U);
        DataCopy(lPartGm_[splitMLOff + static_cast<uint64_t>(hgBase) * 8U], lPack, numHg * 8U);
        SetFlag<HardEvent::MTE3_V>(2);
        WaitFlag<HardEvent::MTE3_V>(2);
    }

    // ===================== Stage 1 AIV: v9 2D Split-Q x Split-KV! =====================
    __aicore__ inline void RunStage1Aiv()
    {
        if (cid_ >= td_.s1QGroups * td_.s1KvSplits) return;
        const uint32_t qGrp    = cid_ / td_.s1KvSplits;
        const uint32_t kvSplit = cid_ % td_.s1KvSplits;
        const uint32_t gStart  = qGrp * td_.s1GroupTiles;
        if (gStart >= td_.s1NumTiles) return;

        const uint32_t base   = commonBlks_ / td_.s1KvSplits;
        const uint32_t rem    = commonBlks_ % td_.s1KvSplits;
        const uint32_t blkCnt = base + (kvSplit < rem ? 1U : 0U);
        if (blkCnt == 0U) return;

        const uint32_t BM = td_.s1BM;
        const uint32_t mAct = td_.bAct * GQA_H;
        const uint32_t subM = (td_.bAct == 1U) ? 4U : (BM / 2U);
        const uint32_t rowStrideAiv = (td_.bAct == 1U) ? 4U : (BM / 2U);
        const uint64_t wsSBase0 = static_cast<uint64_t>(cid_) * 2ULL * wsSStride_;
        const uint64_t wsPBase0 = static_cast<uint64_t>(cid_) * 2ULL * wsPStride_;
        const uint64_t wsOBase  = static_cast<uint64_t>(cid_) * 2ULL * wsOStride_ + static_cast<uint64_t>(vid_) * rowStrideAiv * HEAD_DIM;

        const uint32_t numSuper = (blkCnt + 1U) >> 1;
        uint32_t nQt = td_.s1NumTiles - gStart;
        if (nQt > td_.s1GroupTiles) nQt = td_.s1GroupTiles;

        for (uint32_t qt = 0U; qt < nQt; ++qt) {
            Duplicate(oAcc_[qt * MAX_SUB_M * HEAD_DIM], 0.0f, subM * HEAD_DIM);
            Duplicate(MAcc(qt), -1e30f, 32);
            Duplicate(LAcc(qt), 0.0f, 32);
        }
        PipeBarrier<PIPE_V>();

        bool pUbBusy[2] = {false, false};
        const uint32_t totalSteps = numSuper * nQt;
        for (uint32_t step = 0U; step < totalSteps; ++step) {
            const uint32_t pp = step & 1U;
            const uint32_t sb = step / nQt;
            const uint32_t qt = step - sb * nQt;
            const uint32_t curBN = (sb * 2U + 1U < blkCnt) ? SUPER_BN : BLK_SIZE;
            const uint64_t myRowOffBN = static_cast<uint64_t>(vid_) * rowStrideAiv * curBN;
            AivStepOnlineSoftmaxAndAccum(
                qt, pp, subM, curBN, curBN, curBN,
                wsSBase0 + pp * wsSStride_ + myRowOffBN,
                wsPBase0 + pp * wsPStride_ + myRowOffBN,
                wsOBase  + pp * wsOStride_,
                pUbBusy);
        }
        if (pUbBusy[0]) WaitFlag<HardEvent::MTE3_V>(0);
        if (pUbBusy[1]) WaitFlag<HardEvent::MTE3_V>(1);

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        // Write to splitIdx = kvSplit (disjoint rowOff ranges across qGrps!)
        uint64_t splitOOff = static_cast<uint64_t>(kvSplit) * td_.mPad * HEAD_DIM;
        for (uint32_t qt = 0U; qt < nQt; ++qt) {
            uint32_t rowOff = (gStart + qt) * BM + vid_ * rowStrideAiv;
            if (rowOff >= mAct) continue;
            uint32_t validRows = mAct - rowOff;
            if (validRows > subM) validRows = subM;
            DataCopy(oPartGm_[splitOOff + static_cast<uint64_t>(rowOff) * HEAD_DIM],
                     oAcc_[qt * MAX_SUB_M * HEAD_DIM], validRows * HEAD_DIM);
            StoreMLHalfGroups(kvSplit, rowOff, validRows, MAcc(qt), LAcc(qt));
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void RunStage2Aiv()
    {
        uint32_t totalTasks = nGrp_ * effTailSplits_;
        uint64_t wsSBase0 = static_cast<uint64_t>(cid_) * 2ULL * wsSStride_;
        uint64_t wsPBase0 = static_cast<uint64_t>(cid_) * 2ULL * wsPStride_;
        uint64_t wsOBase0 = static_cast<uint64_t>(cid_) * 2ULL * wsOStride_;

        for (uint32_t task = cid_; task < totalTasks; task += td_.numAic) {
            uint32_t g  = task / effTailSplits_;
            uint32_t ls = task - g * effTailSplits_;
            uint32_t b0 = grpStart_[g];
            uint32_t gSize = grpSize_[g];
            uint32_t nblkG = grpEndBlk_[g];
            if (nblkG <= commonBlks_) continue;

            uint32_t tailBlks = nblkG - commonBlks_;
            uint32_t tBase = tailBlks / effTailSplits_;
            uint32_t tRem  = tailBlks % effTailSplits_;
            uint32_t myStart = commonBlks_ + ls * tBase + (ls < tRem ? ls : tRem);
            uint32_t myCnt   = tBase + (ls < tRem ? 1U : 0U);
            if (myCnt == 0U) continue;

            uint32_t mySubM = 0U;
            uint32_t wsRowOff = 0U;
            int32_t slA = 0;
            int32_t slB = 0;
            if (gSize == 1U) {
                mySubM = 4U;
                wsRowOff = vid_ * 4U;
                slA = sls_[b0];
                slB = slA;
            } else if (gSize == 2U) {
                mySubM = 8U;
                wsRowOff = vid_ * 8U;
                slA = sls_[b0 + vid_];
                slB = slA;
            } else {
                uint32_t localStart = (vid_ == 0U) ? 0U : 2U;
                uint32_t localCnt   = (vid_ == 0U) ? 2U : (gSize - 2U);
                mySubM = localCnt * GQA_H;
                wsRowOff = localStart * GQA_H;
                slA = sls_[b0 + localStart];
                slB = (localCnt == 2U) ? sls_[b0 + localStart + 1U] : slA;
            }

            const uint64_t wsOMy = wsOBase0 + static_cast<uint64_t>(wsRowOff) * HEAD_DIM;

            Duplicate(oAcc_[0], 0.0f, mySubM * HEAD_DIM);
            Duplicate(MAcc(0), -1e30f, 32);
            Duplicate(LAcc(0), 0.0f, 32);
            PipeBarrier<PIPE_V>();

            bool pUbBusy[2] = {false, false};
            const uint32_t numSuper = (myCnt + 1U) >> 1;
            for (uint32_t sb = 0U; sb < numSuper; ++sb) {
                const uint32_t pp = sb & 1U;
                const uint32_t curBN = (sb * 2U + 1U < myCnt) ? SUPER_BN : BLK_SIZE;
                const uint32_t blkTokStart = (myStart + sb * 2U) * BLK_SIZE;
                const uint32_t vt0 = (blkTokStart + curBN <= static_cast<uint32_t>(slA))
                                     ? curBN : (static_cast<uint32_t>(slA) > blkTokStart ? (static_cast<uint32_t>(slA) - blkTokStart) : 0U);
                const uint32_t vt1 = (mySubM >= 16U)
                                     ? ((blkTokStart + curBN <= static_cast<uint32_t>(slB))
                                        ? curBN : (static_cast<uint32_t>(slB) > blkTokStart ? (static_cast<uint32_t>(slB) - blkTokStart) : 0U))
                                     : curBN;
                const uint64_t myRowOffBN = static_cast<uint64_t>(wsRowOff) * curBN;
                AivStepOnlineSoftmaxAndAccum(
                    0U, pp, mySubM, curBN, vt0, vt1,
                    wsSBase0 + pp * wsSStride_ + myRowOffBN,
                    wsPBase0 + pp * wsPStride_ + myRowOffBN,
                    wsOMy + pp * wsOStride_,
                    pUbBusy);
            }
            if (pUbBusy[0]) WaitFlag<HardEvent::MTE3_V>(0);
            if (pUbBusy[1]) WaitFlag<HardEvent::MTE3_V>(1);

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            uint32_t splitIdx = td_.s1KvSplits + ls;
            uint32_t rowOff = b0 * GQA_H + wsRowOff;
            DataCopy(oPartGm_[static_cast<uint64_t>(splitIdx) * td_.mPad * HEAD_DIM + static_cast<uint64_t>(rowOff) * HEAD_DIM],
                     oAcc_[0], mySubM * HEAD_DIM);
            StoreMLHalfGroups(splitIdx, rowOff, mySubM, MAcc(0), LAcc(0));
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }

    // ===================== Stage 3 AIV: v9 4-Head Batched for B>=12 + 1-Head for B<12 =====================
    __aicore__ inline void RunStage3AivBatched4()
    {
        const uint32_t numAiv     = td_.numAic * 2U;
        const uint32_t nS1        = (commonBlks_ < td_.s1KvSplits) ? commonBlks_ : td_.s1KvSplits;
        const uint32_t totalHg    = td_.bAct * 2U; // 2 half-groups of 4 heads per sequence
        constexpr uint32_t kRows4 = 4U;
        constexpr uint32_t kElems4 = kRows4 * HEAD_DIM; // 1024 floats (4 KB)

        auto oOut = oAcc_[0]; // 4 * 256 floats
        auto wUb  = vecUb_[0]; // 4 * 64 = 256 floats

        for (uint32_t hgIdx = vcid_; hgIdx < totalHg; hgIdx += numAiv) {
            const uint32_t b       = hgIdx >> 1;
            const uint32_t rowBase = hgIdx << 2;

            const int32_t sl        = sls_[b];
            const uint32_t nblkB    = (sl > 0) ? (static_cast<uint32_t>(sl) + BLK_SIZE - 1U) / BLK_SIZE : 0U;
            const uint32_t tailBlks = (nblkB > commonBlks_) ? (nblkB - commonBlks_) : 0U;
            const uint32_t nS2      = (tailBlks < effTailSplits_) ? tailBlks : effTailSplits_;
            const uint32_t nActive  = nS1 + nS2;

            if (nActive == 0U) {
                Duplicate(oOut, 0.0f, kElems4);
                PipeBarrier<PIPE_V>();
                Cast(pUb_, oOut, RoundMode::CAST_RINT, kElems4);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(outGm_[static_cast<uint64_t>(rowBase) * HEAD_DIM], pUb_, kElems4);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                continue;
            }

            uint32_t splits[48];
            uint32_t cnt = 0U;
            for (uint32_t s = 0U; s < nS1; ++s)   splits[cnt++] = s;
            for (uint32_t ls = 0U; ls < nS2; ++ls) splits[cnt++] = td_.s1KvSplits + ls;

            // 1. Load mPart & lPart ONCE for all 4 heads! (4x fewer 32B GM reads!)
            for (uint32_t k = 0U; k < nActive; ++k) {
                const uint64_t mlOff = static_cast<uint64_t>(splits[k]) * td_.mSlotStride + static_cast<uint64_t>(hgIdx) * 8U;
                DataCopy(redUb_[k * 8U],        mPartGm_[mlOff], 8);
                DataCopy(redUb_[384U + k * 8U], lPartGm_[mlOff], 8);
            }
            // Preload split 0 of all 4 rows (4 KB contiguous burst!)
            DataCopy(sUb_[0],
                     oPartGm_[static_cast<uint64_t>(splits[0]) * td_.mPad * HEAD_DIM +
                              static_cast<uint64_t>(rowBase) * HEAD_DIM],
                     kElems4);
            SetFlag<HardEvent::MTE2_S>(0);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_S>(0);

            for (uint32_t lane = 0U; lane < 4U; ++lane) {
                float mMaxVal = redUb_.GetValue(lane);
                for (uint32_t k = 1U; k < nActive; ++k) {
                    float mv = redUb_.GetValue(k * 8U + lane);
                    if (mv > mMaxVal) mMaxVal = mv;
                }
                for (uint32_t k = 0U; k < nActive; ++k) {
                    wUb.SetValue(lane * 64U + k, redUb_.GetValue(k * 8U + lane) - mMaxVal);
                }
                for (uint32_t k = nActive; k < 64U; ++k) {
                    wUb.SetValue(lane * 64U + k, -1e30f);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            Exp(wUb, wUb, 256U);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            float ws[4][48];
            float invL[4];
            for (uint32_t lane = 0U; lane < 4U; ++lane) {
                float lTot = 0.0f;
                for (uint32_t k = 0U; k < nActive; ++k) {
                    float wk = wUb.GetValue(lane * 64U + k);
                    ws[lane][k] = wk;
                    lTot += wk * redUb_.GetValue(384U + k * 8U + lane);
                }
                invL[lane] = 1.0f / lTot;
            }

            // 2. Double-buffered 4KB oPart reduction across all active splits!
            SetFlag<HardEvent::V_MTE2>(1);
            for (uint32_t k = 0U; k < nActive; ++k) {
                const uint32_t curSlot = k & 1U;
                const uint32_t curOff  = curSlot * kElems4;
                if (k + 1U < nActive) {
                    const uint32_t nxtSlot = 1U - curSlot;
                    WaitFlagConst<HardEvent::V_MTE2>(nxtSlot);
                    DataCopy(sUb_[nxtSlot * kElems4],
                             oPartGm_[static_cast<uint64_t>(splits[k + 1U]) * td_.mPad * HEAD_DIM +
                                      static_cast<uint64_t>(rowBase) * HEAD_DIM],
                             kElems4);
                    SetFlagConst<HardEvent::MTE2_V>(nxtSlot);
                } else if (td_.hasGate != 0U) {
                    DataCopy(pUb_, gateGm_[static_cast<uint64_t>(rowBase) * HEAD_DIM], kElems4);
                    SetFlag<HardEvent::MTE2_V>(2);
                }

                WaitFlagConst<HardEvent::MTE2_V>(curSlot);
                if (k == 0U) {
                    Muls(oOut[0],   sUb_[curOff + 0],   ws[0][0], HEAD_DIM);
                    Muls(oOut[256], sUb_[curOff + 256], ws[1][0], HEAD_DIM);
                    Muls(oOut[512], sUb_[curOff + 512], ws[2][0], HEAD_DIM);
                    Muls(oOut[768], sUb_[curOff + 768], ws[3][0], HEAD_DIM);
                } else {
                    Axpy(oOut[0],   sUb_[curOff + 0],   ws[0][k], HEAD_DIM);
                    Axpy(oOut[256], sUb_[curOff + 256], ws[1][k], HEAD_DIM);
                    Axpy(oOut[512], sUb_[curOff + 512], ws[2][k], HEAD_DIM);
                    Axpy(oOut[768], sUb_[curOff + 768], ws[3][k], HEAD_DIM);
                }
                SetFlagConst<HardEvent::V_MTE2>(curSlot);
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);

            Muls(oOut[0],   oOut[0],   invL[0], HEAD_DIM);
            Muls(oOut[256], oOut[256], invL[1], HEAD_DIM);
            Muls(oOut[512], oOut[512], invL[2], HEAD_DIM);
            Muls(oOut[768], oOut[768], invL[3], HEAD_DIM);
            PipeBarrier<PIPE_V>();

            if (td_.hasGate != 0U) {
                WaitFlag<HardEvent::MTE2_V>(2);
                Cast(sUb_[0], pUb_, RoundMode::CAST_NONE, kElems4);
                PipeBarrier<PIPE_V>();
                Muls(sUb_[0], sUb_[0], -1.0f, kElems4);
                PipeBarrier<PIPE_V>();
                Exp(sUb_[0], sUb_[0], kElems4);
                PipeBarrier<PIPE_V>();
                Adds(sUb_[0], sUb_[0], 1.0f, kElems4);
                PipeBarrier<PIPE_V>();
                Div(oOut, oOut, sUb_[0], kElems4);
                PipeBarrier<PIPE_V>();
            }

            Cast(pUb_, oOut, RoundMode::CAST_RINT, kElems4);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(outGm_[static_cast<uint64_t>(rowBase) * HEAD_DIM], pUb_, kElems4);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
    }

    __aicore__ inline void RunStage3Aiv()
    {
        if (td_.bAct >= 12U) {
            RunStage3AivBatched4();
            return;
        }
        const uint32_t numAiv     = td_.numAic * 2U;
        const uint32_t nS1        = (commonBlks_ < td_.s1KvSplits) ? commonBlks_ : td_.s1KvSplits;
        const uint32_t totalTasks = td_.bAct * GQA_H;

        auto oOut = oAcc_[0];
        auto wUb  = MCur();

        for (uint32_t task = vcid_; task < totalTasks; task += numAiv) {
            const uint32_t b      = task >> 3;
            const uint32_t h      = task & 7U;
            const uint32_t rowIdx = task;
            const uint32_t hgIdx  = rowIdx >> 2;
            const uint32_t lane   = h & 3U;

            const int32_t sl        = sls_[b];
            const uint32_t nblkB    = (sl > 0) ? (static_cast<uint32_t>(sl) + BLK_SIZE - 1U) / BLK_SIZE : 0U;
            const uint32_t tailBlks = (nblkB > commonBlks_) ? (nblkB - commonBlks_) : 0U;
            const uint32_t nS2      = (tailBlks < effTailSplits_) ? tailBlks : effTailSplits_;
            const uint32_t nActive  = nS1 + nS2;

            if (nActive == 0U) {
                Duplicate(oOut, 0.0f, HEAD_DIM);
                PipeBarrier<PIPE_V>();
                Cast(pUb_, oOut, RoundMode::CAST_RINT, HEAD_DIM);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(outGm_[static_cast<uint64_t>(rowIdx) * HEAD_DIM], pUb_, HEAD_DIM);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                continue;
            }

            uint32_t splits[48];
            uint32_t cnt = 0U;
            for (uint32_t s = 0U; s < nS1; ++s)   splits[cnt++] = s;
            for (uint32_t ls = 0U; ls < nS2; ++ls) splits[cnt++] = td_.s1KvSplits + ls;

            for (uint32_t k = 0U; k < nActive; ++k) {
                const uint64_t mlOff = static_cast<uint64_t>(splits[k]) * td_.mSlotStride + static_cast<uint64_t>(hgIdx) * 8U;
                DataCopy(redUb_[k * 8U],        mPartGm_[mlOff], 8);
                DataCopy(redUb_[384U + k * 8U], lPartGm_[mlOff], 8);
            }
            DataCopy(sUb_[0],
                     oPartGm_[static_cast<uint64_t>(splits[0]) * td_.mPad * HEAD_DIM +
                              static_cast<uint64_t>(rowIdx) * HEAD_DIM],
                     HEAD_DIM);
            SetFlag<HardEvent::MTE2_S>(0);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_S>(0);

            float mMaxVal = redUb_.GetValue(lane);
            for (uint32_t k = 1U; k < nActive; ++k) {
                float mv = redUb_.GetValue(k * 8U + lane);
                if (mv > mMaxVal) mMaxVal = mv;
            }
            for (uint32_t k = 0U; k < nActive; ++k) {
                wUb.SetValue(k, redUb_.GetValue(k * 8U + lane) - mMaxVal);
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
            const uint32_t nAl8 = (nActive + 7U) & ~7U;
            Exp(wUb, wUb, nAl8);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            float ws[48];
            float lTotVal = 0.0f;
            for (uint32_t k = 0U; k < nActive; ++k) {
                float wk = wUb.GetValue(k);
                ws[k] = wk;
                lTotVal += wk * redUb_.GetValue(384U + k * 8U + lane);
            }
            const float invL = 1.0f / lTotVal;

            SetFlag<HardEvent::V_MTE2>(1);
            for (uint32_t k = 0U; k < nActive; ++k) {
                const uint32_t curSlot = k & 1U;
                const uint32_t curOff  = curSlot * HEAD_DIM;
                if (k + 1U < nActive) {
                    const uint32_t nxtSlot = 1U - curSlot;
                    WaitFlagConst<HardEvent::V_MTE2>(nxtSlot);
                    DataCopy(sUb_[nxtSlot * HEAD_DIM],
                             oPartGm_[static_cast<uint64_t>(splits[k + 1U]) * td_.mPad * HEAD_DIM +
                                      static_cast<uint64_t>(rowIdx) * HEAD_DIM],
                             HEAD_DIM);
                    SetFlagConst<HardEvent::MTE2_V>(nxtSlot);
                } else if (td_.hasGate != 0U) {
                    DataCopy(pUb_, gateGm_[static_cast<uint64_t>(rowIdx) * HEAD_DIM], HEAD_DIM);
                    SetFlag<HardEvent::MTE2_V>(2);
                }

                WaitFlagConst<HardEvent::MTE2_V>(curSlot);
                if (k == 0U) Muls(oOut, sUb_[curOff], ws[0], HEAD_DIM);
                else         Axpy(oOut, sUb_[curOff], ws[k], HEAD_DIM);
                SetFlagConst<HardEvent::V_MTE2>(curSlot);
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);

            Muls(oOut, oOut, invL, HEAD_DIM);
            PipeBarrier<PIPE_V>();

            if (td_.hasGate != 0U) {
                WaitFlag<HardEvent::MTE2_V>(2);
                Cast(sUb_[0], pUb_, RoundMode::CAST_NONE, HEAD_DIM);
                PipeBarrier<PIPE_V>();
                Muls(sUb_[0], sUb_[0], -1.0f, HEAD_DIM);
                PipeBarrier<PIPE_V>();
                Exp(sUb_[0], sUb_[0], HEAD_DIM);
                PipeBarrier<PIPE_V>();
                Adds(sUb_[0], sUb_[0], 1.0f, HEAD_DIM);
                PipeBarrier<PIPE_V>();
                Div(oOut, oOut, sUb_[0], HEAD_DIM);
                PipeBarrier<PIPE_V>();
            }

            Cast(pUb_, oOut, RoundMode::CAST_RINT, HEAD_DIM);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(outGm_[static_cast<uint64_t>(rowIdx) * HEAD_DIM], pUb_, HEAD_DIM);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
    }

private:
    CascadeFlashDecodeTilingData td_;
    uint32_t cid_ = 0;
    uint32_t vid_ = 0;
    uint32_t vcid_ = 0;
    uint32_t commonBlks_ = 0;
    uint32_t nGrp_ = 0;
    uint32_t effTailSplits_ = 1;
    uint32_t grpStart_[128];
    uint32_t grpSize_[128];
    uint32_t grpEndBlk_[128];
    int32_t  sls_[128];

    uint64_t wsSStride_ = 0;
    uint64_t wsPStride_ = 0;
    uint64_t wsOStride_ = 0;

    GlobalTensor<bfloat16_t> qGm_, kGm_, vGm_, gateGm_, outGm_, wsPGm_;
    GlobalTensor<int32_t> btGm_, slGm_, wsMetaGm_;
    GlobalTensor<float> oPartGm_, mPartGm_, lPartGm_, wsSGm_, wsOGm_;

    TPipe pipe_;
    TBuf<TPosition::A1>  qL1Buf_, pL1Buf_;
    TBuf<TPosition::B1>  kL1Buf_, vL1Buf_;
    TBuf<TPosition::A2>  aL0Buf_;
    TBuf<TPosition::B2>  bL0Buf_;
    TBuf<TPosition::CO1> cL0Buf_;
    LocalTensor<bfloat16_t> qL1_, kL1_, vL1_, pL1_, aL0_, bL0_;
    LocalTensor<float> cL0_;

    TBuf<TPosition::VECCALC> oAccBuf_, sBuf_, pBuf_, redBuf_, brcBuf_, vecBuf_;
    LocalTensor<float> oAcc_, sUb_, redUb_, brcUb_, vecUb_;
    LocalTensor<bfloat16_t> pUb_;
};

} // namespace

extern "C" __global__ __aicore__ void cascade_flash_decode(
    GM_ADDR query, GM_ADDR k_cache, GM_ADDR v_cache,
    GM_ADDR block_table, GM_ADDR seq_lens, GM_ADDR gate, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(CascadeFlashDecodeTilingData);
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    if (TILING_KEY_IS(1)) {
        CascadeFlashDecodeV9Kernel<32U, 2U, 3U, 2U> op;
        op.Init(query, k_cache, v_cache, block_table, seq_lens, gate, out, userWs, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        CascadeFlashDecodeV9Kernel<64U, 2U, 3U, 2U> op;
        op.Init(query, k_cache, v_cache, block_table, seq_lens, gate, out, userWs, tilingData);
        op.Process();
    }
}

