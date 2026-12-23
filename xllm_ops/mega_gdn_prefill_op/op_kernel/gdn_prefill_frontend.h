// Reusable prefill GDN frontend helpers.
//
// RunConv performs causal convolution, cache update, SiLU, and packed normalized
// Q/K/V preparation. PrepareGate produces the FP32 decay and FP16/BF16 gate
// tensors consumed by the GDN pipeline.

#pragma once

#ifndef GDN_D
#define GDN_D 128
#endif
#ifndef GDN_C
#define GDN_C 128
#endif
#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t*
#endif

#include "acl/acl.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#define CAUSAL_CONV1D_SKIP_TPL_REGISTRATION
#if defined(GDN_PREFILL_ARCH_A5)
#define CAUSAL_CONV1D_DISABLE_LEGACY_PACKED_QKV_MAPPING
#endif
#ifndef GDN_PREFILL_PACKED_QKV_DTYPE
#define GDN_PREFILL_PACKED_QKV_DTYPE bfloat16_t
#endif
#define DTYPE_Y GDN_PREFILL_PACKED_QKV_DTYPE
#include "../../causal_conv1d/op_kernel/causal_conv1d_fn.h"
#undef DTYPE_Y
#if defined(GDN_PREFILL_ARCH_A5)
#undef CAUSAL_CONV1D_DISABLE_LEGACY_PACKED_QKV_MAPPING
#endif
#undef CAUSAL_CONV1D_SKIP_TPL_REGISTRATION

struct GdnPrefillFrontendTilingData {
    uint32_t num_heads;
    uint32_t num_key_heads;
    uint32_t token_block_size;
    uint32_t token_block_count;
    uint32_t base_dim;
    uint32_t base_dim_count;
    uint32_t conv_dim;
    uint32_t conv_state_slots;
    int64_t total_tokens;
    int64_t conv_slot_stride;
    uint32_t global_null;
};

#ifdef __CCE_AICORE__
namespace gdn_prefill_frontend {

template <typename T, uint32_t dstN, uint32_t dstM = 1>
__aicore__ inline void CopyGmToUbNoClear(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                         uint32_t realSrcN = 1, uint32_t maskShapeM = dstM,
                                         uint32_t maskShapeN = dstN, T padValue = T(0))
{
    const bool isPad = maskShapeN != dstN;
    AscendC::DataCopyExtParams params(maskShapeM, maskShapeN * sizeof(T),
                                      (realSrcN - maskShapeN) * sizeof(T),
                                      (dstN - maskShapeN) * sizeof(T) / 32, 0);
    AscendC::DataCopyPadExtParams<T> padParams(isPad, 0, 0, padValue);
    AscendC::DataCopyPad(dst, src, params, padParams);
}

template <typename T, uint32_t dstN, uint32_t dstM = 1>
__aicore__ inline void CopyGmToUb(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                  uint32_t realSrcN = 1, uint32_t maskShapeM = dstM,
                                  uint32_t maskShapeN = dstN, T padValue = T(0))
{
    if (maskShapeM != dstM || maskShapeN != dstN) {
        AscendC::Duplicate(dst, padValue, dstM * dstN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
    }
    CopyGmToUbNoClear<T, dstN, dstM>(dst, src, realSrcN, maskShapeM, maskShapeN, padValue);
}

template <typename T, uint32_t srcN, uint32_t srcM = 1>
__aicore__ inline void CopyUbToGm(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> src,
                                  uint32_t realDstN = 1, uint32_t maskShapeM = srcM,
                                  uint32_t maskShapeN = srcN)
{
    AscendC::DataCopyExtParams params(maskShapeM, maskShapeN * sizeof(T),
                                      (srcN - maskShapeN) * sizeof(T) / 32,
                                      (realDstN - maskShapeN) * sizeof(T), 0);
    AscendC::DataCopyPad(dst, src, params);
}

template <typename T, uint32_t widthKey, uint32_t fnPlanKey>
class PrefillConv : public NsCausalConv1d::CausalConv1d<T, CAUSAL_CONV1D_TPL_RUN_MODE_FN,
                                                        widthKey, fnPlanKey> {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR convStateIn,
                                GM_ADDR convStateOut, GM_ADDR packedQkv,
                                const CausalConv1dTilingData *tilingData)
    {
        this->ResetRuntimeState(tilingData);
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
        this->weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight));
        this->convStatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convStateIn));
        this->convStatesOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(convStateOut));
        convStateOutRaw_ = reinterpret_cast<__gm__ T *>(convStateOut);
        this->packedQkvYGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ NsCausalConv1d::PackedQkvT *>(packedQkv));
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
        this->SetPackedQkvRaw(packedQkv);
#endif
        this->InitSharedBuffersAndEvents();
    }

    __aicore__ inline void CleanConvStateRows(int32_t writeCacheIndex,
                                              int32_t stateRowBegin,
                                              int32_t stateRowEnd,
                                              int32_t channelStart,
                                              int32_t baseDim)
    {
#if defined(GDN_PREFILL_ARCH_A5)
        if (writeCacheIndex < 0 ||
            writeCacheIndex >=
                static_cast<int32_t>(this->tilingData_->numCacheLines) ||
            stateRowBegin >= stateRowEnd) {
            return;
        }
        // DCCI cleans the issuing AIV's private cache, so publish each line on
        // the same token/channel task that issued its MTE3 state write.
        pipe_barrier(PIPE_ALL);
        constexpr int32_t kElementsPerCacheLine = 64 / sizeof(T);
        const int32_t dim = static_cast<int32_t>(this->tilingData_->dim);
        for (int32_t stateRow = stateRowBegin; stateRow < stateRowEnd;
             ++stateRow) {
            const int64_t rowOffset =
                (static_cast<int64_t>(writeCacheIndex) *
                     this->tilingData_->stateLen +
                 stateRow) *
                    dim +
                channelStart;
            for (int32_t column = 0; column < baseDim;
                 column += kElementsPerCacheLine) {
                dcci(static_cast<__gm__ void *>(convStateOutRaw_ + rowOffset +
                                                column),
                     SINGLE_CACHE_LINE);
            }
        }
        dsb(DSB_ALL);
#else
        (void)writeCacheIndex;
        (void)stateRowBegin;
        (void)stateRowEnd;
        (void)channelStart;
        (void)baseDim;
#endif
    }

    __aicore__ inline void CopyCheckpointTail(int32_t readCacheIndex,
                                               int32_t writeCacheIndex,
                                               int32_t channelStart,
                                               int32_t baseDim,
                                               bool separateSource)
    {
        if (readCacheIndex < 0 ||
            (!separateSource && readCacheIndex == writeCacheIndex)) {
            return;
        }

        const int32_t stateLen = static_cast<int32_t>(this->tilingData_->stateLen);
        const int32_t width = static_cast<int32_t>(this->tilingData_->width);
        const int32_t dim = static_cast<int32_t>(this->tilingData_->dim);
        auto tmp = this->inBuf.template Get<T>();
        const int64_t rSlotStride = (this->tilingData_->convReadSlotStride > 0)
            ? this->tilingData_->convReadSlotStride : static_cast<int64_t>(stateLen) * dim;
        const int64_t wSlotStride = (this->tilingData_->convWriteSlotStride > 0)
            ? this->tilingData_->convWriteSlotStride : static_cast<int64_t>(stateLen) * dim;
        for (int32_t pos = width - 1; pos < stateLen; ++pos) {
            const int64_t srcOffset =
                static_cast<int64_t>(readCacheIndex) * rSlotStride + static_cast<int64_t>(pos) * dim + channelStart;
            const int64_t dstOffset =
                static_cast<int64_t>(writeCacheIndex) * wSlotStride + static_cast<int64_t>(pos) * dim + channelStart;
            AscendC::DataCopy(tmp, this->convStatesGm[srcOffset], baseDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(
                this->stateShiftMte2ToMte3Event_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(
                this->stateShiftMte2ToMte3Event_);
            AscendC::DataCopy(this->convStatesOutGm[dstOffset], tmp, baseDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(
                this->stateShiftMte3ToMte2Event_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(
                this->stateShiftMte3ToMte2Event_);
        }
    }

    template <typename OutPackedT = NsCausalConv1d::PackedQkvT>
    __aicore__ inline void ProcessSingle(int32_t readCacheIndex,
                                         int32_t writeCacheIndex,
                                         bool separateSource = false,
                                         bool skipStateWriteback = false
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
                                         , NsCausalConv1d::Fp16SafeRangeStats *fp16SafeStats = nullptr
#endif
                                         )
    {
        const int32_t processReadCacheIndex =
            separateSource && readCacheIndex >= 0 ? 0 : readCacheIndex;
        const int32_t blockIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
        const int32_t tokenCount = static_cast<int32_t>(this->tilingData_->cuSeqlen);
        const auto task = NsCausalConv1d::ResolveFnPackedQkvBlockTask(
            blockIdx, static_cast<int32_t>(this->tilingData_->tokenBlockCnt),
            static_cast<int32_t>(this->tilingData_->tokenBlockSize), tokenCount,
            static_cast<int32_t>(this->tilingData_->baseDimCnt),
            static_cast<int32_t>(this->tilingData_->baseDim),
            static_cast<int32_t>(this->tilingData_->dim),
            static_cast<int32_t>(this->tilingData_->packedQDim),
            static_cast<int32_t>(this->tilingData_->packedKDim),
            static_cast<int32_t>(this->tilingData_->packedVDim));
        const int32_t minValid = globalNull_ ? 1 : 0;
        if (task.valid && writeCacheIndex >= minValid && writeCacheIndex < static_cast<int32_t>(this->tilingData_->numCacheLines)) {
            const bool hasInit = (readCacheIndex >= minValid && readCacheIndex < static_cast<int32_t>(this->tilingData_->numCacheLines));
            const int32_t effReadIdx = (separateSource && hasInit) ? 0 : readCacheIndex;
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
            this->template ProcessFnChunkPacked<OutPackedT>(
                effReadIdx, writeCacheIndex, hasInit, 0,
                tokenCount, task.tokenStart, task.tokenEnd - task.tokenStart,
                task.channelStart, task.baseDimSize,
                static_cast<int32_t>(this->tilingData_->dim),
                skipStateWriteback, fp16SafeStats);
#else
            (void)skipStateWriteback;
            this->ProcessFnChunk(
                effReadIdx, writeCacheIndex, hasInit, 0,
                tokenCount, task.tokenStart, task.tokenEnd - task.tokenStart,
                task.channelStart, task.baseDimSize,
                static_cast<int32_t>(this->tilingData_->dim));
#endif
            if (!skipStateWriteback) {
                if (task.tokenEnd == tokenCount) {
                    CleanConvStateRows(
                        writeCacheIndex, 0,
                        static_cast<int32_t>(this->tilingData_->width) - 1,
                        task.channelStart, task.baseDimSize);
                }
                if (task.tokenTileId == 0 && hasInit && readCacheIndex != writeCacheIndex) {
                    CopyCheckpointTail(effReadIdx, writeCacheIndex,
                                       task.channelStart, task.baseDimSize,
                                       separateSource);
                    if (readCacheIndex >= 0 &&
                        (separateSource ||
                         readCacheIndex != writeCacheIndex)) {
                        CleanConvStateRows(
                            writeCacheIndex,
                            static_cast<int32_t>(this->tilingData_->width) - 1,
                            static_cast<int32_t>(this->tilingData_->stateLen),
                            task.channelStart, task.baseDimSize);
                    }
                }
            }
        }
        this->ReleaseEvents();
        this->pipe.Destroy();
    }

    template <typename OutPackedT = NsCausalConv1d::PackedQkvT>
    __aicore__ inline void Process(__gm__ int32_t *readStateIndices,
                                   __gm__ int32_t *writeStateIndices,
                                   __gm__ int32_t *cuSeqlens,
                                   int32_t batch,
                                   bool useCompactSnapshot,
                                   bool skipStateWriteback = false
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
                                   , NsCausalConv1d::Fp16SafeRangeStats *fp16SafeStats = nullptr
#endif
                                   )
    {
        const int32_t blockIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
        const int32_t tokenCount = static_cast<int32_t>(this->tilingData_->cuSeqlen);
        const auto task = NsCausalConv1d::ResolveFnPackedQkvBlockTask(
            blockIdx, static_cast<int32_t>(this->tilingData_->tokenBlockCnt),
            static_cast<int32_t>(this->tilingData_->tokenBlockSize), tokenCount,
            static_cast<int32_t>(this->tilingData_->baseDimCnt),
            static_cast<int32_t>(this->tilingData_->baseDim),
            static_cast<int32_t>(this->tilingData_->dim),
            static_cast<int32_t>(this->tilingData_->packedQDim),
            static_cast<int32_t>(this->tilingData_->packedKDim),
            static_cast<int32_t>(this->tilingData_->packedVDim));
        if (task.valid && batch > 0) {
            int32_t left = 0;
            int32_t right = batch;
            while (left < right) {
                const int32_t mid = left + ((right - left) >> 1);
                if (task.tokenStart < cuSeqlens[mid + 1]) {
                    right = mid;
                } else {
                    left = mid + 1;
                }
            }

            int32_t seq = left;
            int32_t cursor = task.tokenStart;
            while (cursor < task.tokenEnd && seq < batch) {
                const int32_t seqStart = cuSeqlens[seq];
                const int32_t seqEnd = cuSeqlens[seq + 1];
                if (cursor < seqStart) {
                    cursor = seqStart;
                }
                if (cursor >= seqEnd) {
                    ++seq;
                    continue;
                }
                const int32_t tileEnd = task.tokenEnd < seqEnd
                                            ? task.tokenEnd
                                            : seqEnd;
                const int32_t tileLen = tileEnd - cursor;
                const int32_t readCacheIndex = readStateIndices[seq];
                const int32_t writeCacheIndex = writeStateIndices[seq];
                const int32_t minValid = globalNull_ ? 1 : 0;
                if (tileLen > 0 && readCacheIndex <
                                       static_cast<int32_t>(this->tilingData_->numCacheLines) &&
                    writeCacheIndex >= minValid && writeCacheIndex <
                                                static_cast<int32_t>(this->tilingData_->numCacheLines)) {
                    const bool hasInit = (readCacheIndex >= minValid);
                    const int32_t processReadCacheIndex =
                        useCompactSnapshot && hasInit
                            ? seq
                            : readCacheIndex;
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
                    this->template ProcessFnChunkPacked<OutPackedT>(
                        processReadCacheIndex, writeCacheIndex,
                        hasInit,
                        seqStart, seqEnd - seqStart, cursor, tileLen,
                        task.channelStart, task.baseDimSize,
                        static_cast<int32_t>(this->tilingData_->dim),
                        skipStateWriteback, fp16SafeStats);
#else
                    (void)skipStateWriteback;
                    this->ProcessFnChunk(
                        processReadCacheIndex, writeCacheIndex,
                        hasInit,
                        seqStart, seqEnd - seqStart, cursor, tileLen,
                        task.channelStart, task.baseDimSize,
                        static_cast<int32_t>(this->tilingData_->dim));
#endif
                    if (!skipStateWriteback) {
                        if (tileEnd == seqEnd) {
                            CleanConvStateRows(
                                writeCacheIndex, 0,
                                static_cast<int32_t>(this->tilingData_->width) - 1,
                                task.channelStart, task.baseDimSize);
                        }
                        if (cursor == seqStart && hasInit && readCacheIndex != writeCacheIndex) {
                            CopyCheckpointTail(processReadCacheIndex,
                                               writeCacheIndex,
                                               task.channelStart,
                                               task.baseDimSize,
                                               useCompactSnapshot);
                            if (processReadCacheIndex >= 0 &&
                                (useCompactSnapshot ||
                                 processReadCacheIndex != writeCacheIndex)) {
                                CleanConvStateRows(
                                    writeCacheIndex,
                                    static_cast<int32_t>(this->tilingData_->width) -
                                        1,
                                    static_cast<int32_t>(
                                        this->tilingData_->stateLen),
                                    task.channelStart, task.baseDimSize);
                            }
                        }
                    }
                }
                cursor = tileEnd;
                ++seq;
            }
        }
        this->ReleaseEvents();
        this->pipe.Destroy();
    }

    __aicore__ inline bool NeedsCompactSnapshot(
        __gm__ int32_t *readStateIndices,
        __gm__ int32_t *writeStateIndices,
        int32_t batch) const
    {
        if (batch <= 1) {
            return false;
        }
        const int32_t minValid = globalNull_ ? 1 : 0;
        for (int32_t readSeq = 0; readSeq < batch; ++readSeq) {
            const int32_t readCacheIndex = readStateIndices[readSeq];
            if (readCacheIndex < minValid) {
                continue;
            }
            for (int32_t writeSeq = 0; writeSeq < batch; ++writeSeq) {
                if (readCacheIndex == writeStateIndices[writeSeq]) {
                    return true;
                }
            }
        }
        return false;
    }

    __aicore__ inline void SnapshotInitialStates(
        GM_ADDR compactSnapshot,
        __gm__ int32_t *readStateIndices,
        int32_t batch)
    {
        const int32_t blockIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
        const int32_t tokenCount = static_cast<int32_t>(this->tilingData_->cuSeqlen);
        const auto task = NsCausalConv1d::ResolveFnPackedQkvBlockTask(
            blockIdx, static_cast<int32_t>(this->tilingData_->tokenBlockCnt),
            static_cast<int32_t>(this->tilingData_->tokenBlockSize), tokenCount,
            static_cast<int32_t>(this->tilingData_->baseDimCnt),
            static_cast<int32_t>(this->tilingData_->baseDim),
            static_cast<int32_t>(this->tilingData_->dim),
            static_cast<int32_t>(this->tilingData_->packedQDim),
            static_cast<int32_t>(this->tilingData_->packedKDim),
            static_cast<int32_t>(this->tilingData_->packedVDim));
        if (!NsCausalConv1d::IsFnInitStateSnapshotOwnerBlock(task)) {
            return;
        }

        const int32_t stateLen = static_cast<int32_t>(this->tilingData_->stateLen);
        const int32_t dim = static_cast<int32_t>(this->tilingData_->dim);
        const int32_t numCacheLines =
            static_cast<int32_t>(this->tilingData_->numCacheLines);
        auto tmp = this->inBuf.template Get<T>();
        AscendC::GlobalTensor<T> snapshotGm;
        snapshotGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(compactSnapshot));
        const int32_t minValid = globalNull_ ? 1 : 0;
        const int64_t rSlotStride = (this->tilingData_->convReadSlotStride > 0)
            ? this->tilingData_->convReadSlotStride : static_cast<int64_t>(stateLen) * dim;
        for (int32_t seq = 0; seq < batch; ++seq) {
            const int32_t readCacheIndex = readStateIndices[seq];
            if (readCacheIndex < minValid || readCacheIndex >= numCacheLines) {
                continue;
            }
            for (int32_t pos = 0; pos < stateLen; ++pos) {
                const int64_t srcOffset =
                    static_cast<int64_t>(readCacheIndex) * rSlotStride + static_cast<int64_t>(pos) * dim +
                    task.channelStart;
                const int64_t dstOffset =
                    (static_cast<int64_t>(seq) * stateLen + pos) * dim +
                    task.channelStart;
                AscendC::DataCopy(tmp, this->convStatesGm[srcOffset],
                                  task.baseDimSize);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(
                    this->stateShiftMte2ToMte3Event_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(
                    this->stateShiftMte2ToMte3Event_);
                AscendC::DataCopy(snapshotGm[dstOffset], tmp,
                                  task.baseDimSize);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(
                    this->stateShiftMte3ToMte2Event_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(
                    this->stateShiftMte3ToMte2Event_);
            }
        }
    }

    __aicore__ inline void SetGlobalNull(bool gn) { globalNull_ = gn; }

    __aicore__ inline void UseCompactSnapshot(GM_ADDR compactSnapshot, CausalConv1dTilingData *mutableTiling)
    {
        this->convStatesGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(compactSnapshot));
        mutableTiling->convReadSlotStride = 0;
    }

private:
    __gm__ T *convStateOutRaw_ = nullptr;
    bool globalNull_ = false;
};

__aicore__ inline int32_t VectorTaskId()
{
#if defined(__DAV_C220_VEC__) || defined(__DAV_VEC__)
    return static_cast<int32_t>(AscendC::GetBlockIdx() / 2 * 2 + AscendC::GetSubBlockIdx());
#else
    return 0;
#endif
}

template <typename OutPackedT = NsCausalConv1d::PackedQkvT>
__aicore__ inline void RunConv(GM_ADDR mixedQkv, GM_ADDR convWeight,
                           GM_ADDR convStateIn, GM_ADDR convStateOut,
                           GM_ADDR readStateIndices, GM_ADDR writeStateIndices,
                           GM_ADDR cuSeqlens, GM_ADDR packedQkv,
                           GM_ADDR compactConvStateSnapshot,
                           const GdnPrefillFrontendTilingData &frontendTiling,
                           uint32_t batchSize, uint32_t convStateLen,
                           GM_ADDR fp16SafeFlagsPtr = nullptr,
                           bool isFallbackPass = false)
{
#if defined(__DAV_C220_VEC__) || defined(__DAV_VEC__)
    CausalConv1dTilingData tiling{};
    tiling.dim = frontendTiling.conv_dim;
    tiling.cuSeqlen = frontendTiling.total_tokens;
    tiling.seqLen = frontendTiling.total_tokens;
    tiling.inputMode = 0;
    tiling.width = 4;
    tiling.stateLen = convStateLen;
    tiling.numCacheLines = frontendTiling.conv_state_slots;
    tiling.batch = batchSize;
    tiling.activationMode = CAUSAL_CONV1D_ACTIVATION_SILU_PACKED_QKV;
    tiling.padSlotId = -1;
    tiling.hasBias = 0;
    tiling.packedQDim = frontendTiling.num_key_heads * GDN_D;
    tiling.packedKDim = frontendTiling.num_key_heads * GDN_D;
    tiling.packedVDim = frontendTiling.num_heads * GDN_D;
    tiling.packedHeadDim = GDN_D;
    tiling.baseDim = frontendTiling.base_dim;
    tiling.baseDimCnt = frontendTiling.base_dim_count;
    tiling.hasNumAcceptedTokens = 0;
    tiling.hasCacheIndices = 0;
    tiling.hasInitialStateMode = 0;
    tiling.hasInitStateWorkspace = 0;
    tiling.tokenBlockSize = frontendTiling.token_block_size;
    tiling.tokenBlockCnt = frontendTiling.token_block_count;
    tiling.hasExplicitTokenSeqRanges = 0;
    tiling.convReadSlotStride = frontendTiling.conv_slot_stride;
    tiling.convWriteSlotStride = frontendTiling.conv_slot_stride;

    PrefillConv<bfloat16_t, CAUSAL_CONV1D_TPL_WIDTH_4,
                CAUSAL_CONV1D_TPL_FN_PLAN_CUTBSD> op;
    op.SetGlobalNull(frontendTiling.global_null != 0);
    op.Init(mixedQkv, convWeight, convStateIn, convStateOut, packedQkv, &tiling);
    auto readIndices = reinterpret_cast<__gm__ int32_t *>(readStateIndices);
    auto writeIndices = reinterpret_cast<__gm__ int32_t *>(writeStateIndices);
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
    NsCausalConv1d::Fp16SafeRangeStats safeStats{};
    const bool collectSafeStats =
        AscendC::IsSameType<OutPackedT, half>::value &&
        fp16SafeFlagsPtr != nullptr && !isFallbackPass;
    NsCausalConv1d::Fp16SafeRangeStats *safeStatsPtr =
        collectSafeStats ? &safeStats : nullptr;
#else
    (void)fp16SafeFlagsPtr;
#endif
    if (batchSize == 1) {
        const int32_t readCacheIndex = readIndices[0];
        const int32_t writeCacheIndex = writeIndices[0];
        const int32_t minValid = (frontendTiling.global_null != 0) ? 1 : 0;
        const bool useCompactSnapshot =
            compactConvStateSnapshot != nullptr && readCacheIndex >= minValid &&
            readCacheIndex < static_cast<int32_t>(
                                 frontendTiling.conv_state_slots) &&
            readCacheIndex == writeCacheIndex;
        if (useCompactSnapshot) {
            if (!isFallbackPass) {
                op.SnapshotInitialStates(compactConvStateSnapshot, readIndices, 1);
                // No token tile may read or overwrite the aliased cache slot until
                // every channel slice of sequence 0 has reached the snapshot.
#if defined(GDN_PREFILL_ARCH_A5)
                pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#else
#if defined(__DAV_C220_VEC__)
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
                AscendC::SyncAll();
#endif
            }
            op.UseCompactSnapshot(compactConvStateSnapshot, &tiling);
        }
        op.template ProcessSingle<OutPackedT>(
            readCacheIndex, writeCacheIndex, useCompactSnapshot, isFallbackPass
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
            , safeStatsPtr
#endif
        );
    } else {
        const bool useCompactSnapshot =
            compactConvStateSnapshot != nullptr &&
            op.NeedsCompactSnapshot(readIndices, writeIndices,
                                    static_cast<int32_t>(batchSize));
        if (useCompactSnapshot) {
            if (!isFallbackPass) {
                op.SnapshotInitialStates(compactConvStateSnapshot, readIndices,
                                         static_cast<int32_t>(batchSize));
#if defined(GDN_PREFILL_ARCH_A5)
                pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#else
#if defined(__DAV_C220_VEC__)
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
                AscendC::SyncAll();
#endif
            }
            op.UseCompactSnapshot(compactConvStateSnapshot, &tiling);
        }
        op.template Process<OutPackedT>(
            readIndices, writeIndices,
            reinterpret_cast<__gm__ int32_t *>(cuSeqlens),
            static_cast<int32_t>(batchSize), useCompactSnapshot, isFallbackPass
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
            , safeStatsPtr
#endif
        );
    }
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
    if (collectSafeStats) {
        int32_t fallbackFlag = 0;
        if (safeStats.vElemCount > 0) {
            const bool vMaxUnsafe = !(safeStats.vMax <= 512.0f);
            const bool vSmallUnsafe =
                !(safeStats.vClampedSum >=
                  0.005f * static_cast<float>(safeStats.vElemCount));
            if (vMaxUnsafe || vSmallUnsafe) {
                fallbackFlag = 1;
            }
        }
        if (safeStats.qkHeadCount > 0) {
            // sumF[h] = ||head_h||_2^2; clamp at 0.32f (= 128 * 0.05^2).
            // Overflow: 262144.0f (= 512^2); small-value: 0.0032f (= 128 * 0.005^2).
            const bool qkMaxUnsafe = !(safeStats.qkMaxSq <= 262144.0f);
            const bool qkSmallUnsafe =
                !(safeStats.qkClampedSqSum >=
                  0.0032f * static_cast<float>(safeStats.qkHeadCount));
            if (qkMaxUnsafe || qkSmallUnsafe) {
                fallbackFlag = 1;
            }
        }
        const int32_t taskId = VectorTaskId();
        AscendC::GlobalTensor<int32_t> flagGm;
        flagGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(fp16SafeFlagsPtr));
        const int64_t flagOffset = static_cast<int64_t>(taskId) * 16;
        flagGm.SetValue(flagOffset, fallbackFlag);
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<
            int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_ALL>(flagGm[flagOffset]);
        __asm__ __volatile__("");
    }
#endif
#else
    (void)mixedQkv;
    (void)convWeight;
    (void)convStateIn;
    (void)convStateOut;
    (void)readStateIndices;
    (void)writeStateIndices;
    (void)cuSeqlens;
    (void)packedQkv;
    (void)compactConvStateSnapshot;
    (void)frontendTiling;
    (void)batchSize;
    (void)convStateLen;
    (void)fp16SafeFlagsPtr;
    (void)isFallbackPass;
#endif
}

template <typename BetaT = bfloat16_t>
__aicore__ inline void PrepareGate(GM_ADDR aPtr, GM_ADDR bPtr, GM_ADDR aLogPtr, GM_ADDR dtBiasPtr,
                                   GM_ADDR gPtr, GM_ADDR betaPtr, int64_t totalTokens,
                                   int32_t numHeads, int32_t vectorTaskCount,
                                   bool roundGToBf16)
{
#if defined(__DAV_C220_VEC__) || defined(__DAV_VEC__)
    static_assert(AscendC::IsSameType<BetaT, half>::value ||
                      AscendC::IsSameType<BetaT, bfloat16_t>::value,
                  "Gate beta output supports FP16 or BF16.");
    if (numHeads <= 0 || numHeads > 64 || vectorTaskCount <= 0) {
        return;
    }
    constexpr int32_t kVectorWidth = 64;
    constexpr int32_t kRowsPerTile = 32;
    constexpr int32_t kTileElements = kRowsPerTile * kVectorWidth;

    const int32_t taskId = VectorTaskId();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 143360);

    auto aLog = ub.GetWithOffset<float>(kVectorWidth, 0);
    auto dtBias = ub.GetWithOffset<float>(kVectorWidth, 256);
    auto negExpARows = ub.GetWithOffset<float>(kTileElements, 512);
    auto dtBiasRows = ub.GetWithOffset<float>(kTileElements, 8704);
    AscendC::LocalTensor<bfloat16_t> aBf16[2] = {
        ub.GetWithOffset<bfloat16_t>(kTileElements, 16896),
        ub.GetWithOffset<bfloat16_t>(kTileElements, 20992),
    };
    AscendC::LocalTensor<bfloat16_t> bBf16[2] = {
        ub.GetWithOffset<bfloat16_t>(kTileElements, 25088),
        ub.GetWithOffset<bfloat16_t>(kTileElements, 29184),
    };
    AscendC::LocalTensor<float> gOut[2] = {
        ub.GetWithOffset<float>(kTileElements, 33280),
        ub.GetWithOffset<float>(kTileElements, 41472),
    };
    AscendC::LocalTensor<bfloat16_t> betaOut[2] = {
        ub.GetWithOffset<bfloat16_t>(kTileElements, 49664),
        ub.GetWithOffset<bfloat16_t>(kTileElements, 53760),
    };
    auto x = ub.GetWithOffset<float>(kTileElements, 57856);
    auto betaX = ub.GetWithOffset<float>(kTileElements, 66048);
    auto absX = ub.GetWithOffset<float>(kTileElements, 74240);
    auto tmp = ub.GetWithOffset<float>(kTileElements, 82432);
    auto betaFp32 = ub.GetWithOffset<float>(kTileElements, 90624);
    auto onePlusY = ub.GetWithOffset<float>(kTileElements, 98816);
    auto cmpMask = ub.GetWithOffset<uint8_t>(kTileElements, 107008);
    auto sigmoidTmp = ub.GetWithOffset<uint8_t>(32768, 109056);

    AscendC::GlobalTensor<float> aLogGm;
    AscendC::GlobalTensor<float> dtBiasGm;
    AscendC::GlobalTensor<bfloat16_t> aGm;
    AscendC::GlobalTensor<bfloat16_t> bGm;
    AscendC::GlobalTensor<float> gGm;
    AscendC::GlobalTensor<BetaT> betaGm;
    aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLogPtr));
    dtBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBiasPtr));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(aPtr));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bPtr));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gPtr));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ BetaT *>(betaPtr));

    // Zero all MTE2 destination buffers once before the loop so padded columns
    // [numHeads..kVectorWidth) remain clean without per-tile Duplicate + V->MTE2 stalls.
    AscendC::Duplicate(aLog, 0.0f, kVectorWidth);
    AscendC::Duplicate(dtBias, 0.0f, kVectorWidth);
    AscendC::Duplicate(aBf16[0], bfloat16_t(0.0f), kTileElements);
    AscendC::Duplicate(aBf16[1], bfloat16_t(0.0f), kTileElements);
    AscendC::Duplicate(bBf16[0], bfloat16_t(0.0f), kTileElements);
    AscendC::Duplicate(bBf16[1], bfloat16_t(0.0f), kTileElements);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);

    CopyGmToUbNoClear<float, kVectorWidth>(aLog[0], aLogGm[0], numHeads, 1, numHeads, 0.0f);
    CopyGmToUbNoClear<float, kVectorWidth>(dtBias[0], dtBiasGm[0], numHeads, 1, numHeads, 0.0f);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
    AscendC::Exp(aLog[0], aLog[0], kVectorWidth);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aLog[0], aLog[0], -1.0f, kVectorWidth);
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t row = 0; row < kRowsPerTile; ++row) {
        AscendC::DataCopy(negExpARows[row * kVectorWidth], aLog[0], kVectorWidth);
        AscendC::DataCopy(dtBiasRows[row * kVectorWidth], dtBias[0], kVectorWidth);
    }
    AscendC::PipeBarrier<PIPE_V>();

    const int64_t rowsPerTask =
        (totalTokens + vectorTaskCount - 1) / vectorTaskCount;
    const int64_t taskStart = static_cast<int64_t>(taskId) * rowsPerTask;
    const int64_t taskEnd = (taskStart + rowsPerTask < totalTokens)
                                ? taskStart + rowsPerTask
                                : totalTokens;
    const int64_t numTiles =
        (taskEnd > taskStart) ? ((taskEnd - taskStart + kRowsPerTile - 1) / kRowsPerTile) : 0;

    if (numTiles > 0) {
        const int32_t valid0 = static_cast<int32_t>(
            (taskStart + kRowsPerTile < taskEnd) ? kRowsPerTile : (taskEnd - taskStart));
        CopyGmToUbNoClear<bfloat16_t, kVectorWidth, kRowsPerTile>(
            aBf16[0][0], aGm[taskStart * numHeads], numHeads, valid0, numHeads, bfloat16_t(0.0f));
        CopyGmToUbNoClear<bfloat16_t, kVectorWidth, kRowsPerTile>(
            bBf16[0][0], bGm[taskStart * numHeads], numHeads, valid0, numHeads, bfloat16_t(0.0f));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    }

    for (int64_t ti = 0; ti < numTiles; ++ti) {
        const int64_t tileStart = taskStart + ti * kRowsPerTile;
        const int32_t validRows = static_cast<int32_t>(
            (tileStart + kRowsPerTile < taskEnd) ? kRowsPerTile : taskEnd - tileStart);
        const uint32_t elements = static_cast<uint32_t>(validRows * kVectorWidth);
        const int32_t cur = static_cast<int32_t>(ti & 1);
        const int32_t nxt = cur ^ 1;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur);

        if (ti + 1 < numTiles) {
            const int64_t nextStart = tileStart + kRowsPerTile;
            const int32_t nextValid = static_cast<int32_t>(
                (nextStart + kRowsPerTile < taskEnd) ? kRowsPerTile : taskEnd - nextStart);
            if (ti >= 1) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
            }
            CopyGmToUbNoClear<bfloat16_t, kVectorWidth, kRowsPerTile>(
                aBf16[nxt][0], aGm[nextStart * numHeads], numHeads, nextValid, numHeads, bfloat16_t(0.0f));
            CopyGmToUbNoClear<bfloat16_t, kVectorWidth, kRowsPerTile>(
                bBf16[nxt][0], bGm[nextStart * numHeads], numHeads, nextValid, numHeads, bfloat16_t(0.0f));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
        }

        AscendC::Cast(x[0], aBf16[cur][0], AscendC::RoundMode::CAST_NONE, elements);
        AscendC::Cast(betaFp32[0], bBf16[cur][0], AscendC::RoundMode::CAST_NONE, elements);
        if (ti + 2 < numTiles) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Add(x[0], x[0], dtBiasRows[0], elements);
        AscendC::Sigmoid(betaFp32[0], betaFp32[0], sigmoidTmp[0], elements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Abs(absX[0], x[0], elements);
        AscendC::CompareScalar(cmpMask[0], x[0], 20.0f, AscendC::CMPMODE::GT, elements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Add(betaX[0], x[0], absX[0], elements);
        AscendC::Muls(tmp[0], absX[0], -1.0f, elements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(betaX[0], betaX[0], 0.5f, elements);
        AscendC::Exp(absX[0], tmp[0], elements);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(onePlusY[0], absX[0], 1.0f, elements);
        AscendC::PipeBarrier<PIPE_V>();
        // Compensated log1p(y) = log(1 + y) + (y - ((1 + y) - 1)) / (1 + y).
        AscendC::Adds(tmp[0], onePlusY[0], -1.0f, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(tmp[0], absX[0], tmp[0], elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(tmp[0], tmp[0], onePlusY[0], elements);
        AscendC::Ln(absX[0], onePlusY[0], elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmp[0], absX[0], tmp[0], elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(betaX[0], betaX[0], tmp[0], elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(betaX[0], cmpMask[0], x[0], betaX[0],
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, elements);
        AscendC::PipeBarrier<PIPE_V>();

        if (ti >= 2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(cur);
        }
        AscendC::Mul(gOut[cur][0], negExpARows[0], betaX[0], elements);
#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
        if constexpr (AscendC::IsSameType<BetaT, half>::value) {
            AscendC::Cast(betaOut[cur][0].template ReinterpretCast<half>(), betaFp32[0],
                          AscendC::RoundMode::CAST_RINT, elements);
        } else {
            AscendC::Cast(betaOut[cur][0], betaFp32[0], AscendC::RoundMode::CAST_RINT, elements);
        }
#else
        AscendC::Cast(betaOut[cur][0], betaFp32[0], AscendC::RoundMode::CAST_RINT, elements);
        if constexpr (AscendC::IsSameType<BetaT, half>::value) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(betaFp32[0], betaOut[cur][0], AscendC::RoundMode::CAST_NONE, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(betaOut[cur][0].template ReinterpretCast<half>(), betaFp32[0],
                          AscendC::RoundMode::CAST_RINT, elements);
        }
#endif
        if (roundGToBf16) {
            AscendC::PipeBarrier<PIPE_V>();
            auto gRoundScratch = tmp.template ReinterpretCast<bfloat16_t>();
            AscendC::Cast(gRoundScratch[0], gOut[cur][0], AscendC::RoundMode::CAST_RINT, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(gOut[cur][0], gRoundScratch[0], AscendC::RoundMode::CAST_NONE, elements);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cur);
        CopyUbToGm<float, kVectorWidth, kRowsPerTile>(
            gGm[tileStart * numHeads], gOut[cur][0], numHeads, validRows, numHeads);
        CopyUbToGm<BetaT, kVectorWidth, kRowsPerTile>(
            betaGm[tileStart * numHeads],
            betaOut[cur][0].template ReinterpretCast<BetaT>(), numHeads,
            validRows, numHeads);
        if (ti + 2 < numTiles) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(cur);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
#endif
}

}  // namespace gdn_prefill_frontend
#endif
