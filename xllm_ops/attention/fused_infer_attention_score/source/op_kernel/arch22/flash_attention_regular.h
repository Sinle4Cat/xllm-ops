/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_regular.h
 * \brief
 */
#ifndef FLASH_ATTENTION_REGULAR_H
#define FLASH_ATTENTION_REGULAR_H

#include "fia_kernel_common.hpp"

using namespace KernelCommon;
using namespace NpuArch;

namespace SplitFuse {
template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          class EpilogueInitOut, bool PAGED_CACHE_FLAG, FaiKernel::MaskType MASK_TYPE = FaiKernel::MaskType::NO_MASK,
          FaiKernel::inputLayout INPUT_LAYOUT = FaiKernel::inputLayout::BSND, class CombineScale = void,
          bool IS_FD = false>
class FAInferKernel {
public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;
    using L1TileShape = typename BlockMmadQK::L1TileShape;

    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutP = typename BlockMmadPV::LayoutA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutV = typename BlockMmadPV::LayoutB;
    static constexpr bool BNBD_FLAG = BlockMmadQK::BNBD_FLAG;

    using ElementMask = typename EpilogueOnlineSoftmax::ElementMask;
    using LayoutMask = typename EpilogueOnlineSoftmax::LayoutMask;
    using ElementSink = typename EpilogueOnlineSoftmax::ElementSink;

    using ElementOTmp = typename EpilogueRescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueRescaleO::LayoutInput;

    using ElementLse = typename EpilogueRescaleO::ElementLse;
    using LayoutLse = typename EpilogueRescaleO::LayoutLse;

    using ElementUpdate = typename EpilogueRescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueRescaleO::LayoutUpdate;

    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using LayoutO = typename EpilogueRescaleO::LayoutOutput;

    static constexpr Epilogue::LseMode LSE_MODE = EpilogueRescaleO::LSE_MODE;
    static constexpr Epilogue::SinkMode SINK_MODE = EpilogueOnlineSoftmax::SINK_MODE;

    struct GlobalTensorBundle {
        AscendC::GlobalTensor<ElementQ>& gQ;
        AscendC::GlobalTensor<ElementK>& gK;
        AscendC::GlobalTensor<ElementK>& gV;
        AscendC::GlobalTensor<ElementQ>& gPseShift;
        AscendC::GlobalTensor<ElementMask>& gMask;
        AscendC::GlobalTensor<int32_t>& gBlockTable;
        AscendC::GlobalTensor<int64_t>& gActualQseqlen;
        AscendC::GlobalTensor<int64_t>& gActualKvseqlen;
        AscendC::GlobalTensor<ElementO>& gO;
        AscendC::GlobalTensor<ElementLse>& gLse;
        AscendC::GlobalTensor<ElementLse>& gLseFD;
        AscendC::GlobalTensor<ElementLse>& gOFD;
        AscendC::GlobalTensor<ElementS>& gS;
        AscendC::GlobalTensor<ElementP>& gP;
        AscendC::GlobalTensor<ElementOTmp>& gOTmp;
        AscendC::GlobalTensor<ElementOTmp>& gOUpdate;
        AscendC::GlobalTensor<ElementSink>& gSink;
    };

    __aicore__ inline FAInferKernel() {}

    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        __gm__ FAInferTilingData* fATilingData = reinterpret_cast<__gm__ FAInferTilingData*>(params.tiling);
        mm1OutSize = fATilingData->mm1OutSize;
        smOnlineOutSize = fATilingData->smOnlineOutSize;
        mm2OutSize = fATilingData->mm2OutSize;
        batch = fATilingData->batch;
        qHeads = fATilingData->numHeads;
        kvHeads = fATilingData->kvHeads;
        embed = fATilingData->embeddingSize;
        embedV = fATilingData->embeddingSizeV;
        pagedBlockSize = fATilingData->blockSize;
        maxNumBlocksPerBatch = fATilingData->maxNumBlocksPerBatch;
        firstBatchTaskNum = fATilingData->firstBatchTaskNum;
        totalTaskNum = fATilingData->totalTaskNum;
        blockSize = fATilingData->blockSize;
        maskType = fATilingData->maskType;
        scaleValue = fATilingData->scaleValue;
        sparseMode = fATilingData->sparseMode;
        preToken = fATilingData->preToken;
        nextToken = fATilingData->nextToken;
        pseQ = fATilingData->pseQ;
        pseKv = fATilingData->pseKv;
        pseShiftByBatch = fATilingData->pseShiftByBatch;
        pseShiftGlobal = fATilingData->pseShiftGlobal;
        keyBnStride = fATilingData->keyStrides.bnStride;
        valueBnStride = fATilingData->valueStrides.bnStride;
        uint64_t Lsesize = 0;
        uint64_t Losize = 0;
        if constexpr (IS_FD) {
            Lsesize = fATilingData->splitLseTotalSize;
            Losize = fATilingData->splitOTotalSize;
        }

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::ListTensorDesc keyListTensorDescInit((__gm__ void*)params.k);
        __gm__ uint8_t* currentKey = (__gm__ uint8_t*)keyListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
        AscendC::ListTensorDesc valueListTensorDescInit((__gm__ void*)params.v);
        __gm__ uint8_t* currentValue = (__gm__ uint8_t*)valueListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)currentKey);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)currentValue);
        AscendC::GlobalTensor<ElementQ> gPseShift;
        gPseShift.SetGlobalBuffer((__gm__ ElementQ*)params.pseShift);
        AscendC::GlobalTensor<int64_t> gActualQseqlen;
        AscendC::GlobalTensor<ElementMask> gMask;
        gMask.SetGlobalBuffer((__gm__ ElementMask*)params.mask);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        gActualQseqlen.SetGlobalBuffer((__gm__ int64_t*)params.actualQseqlen);
        AscendC::GlobalTensor<int64_t> gActualKvseqlen;
        gActualKvseqlen.SetGlobalBuffer((__gm__ int64_t*)params.actualKvseqlen);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.lse);
        AscendC::GlobalTensor<ElementLse> gLseFD;
        AscendC::GlobalTensor<ElementLse> gOFD;
        if constexpr (IS_FD) {
            gLseFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace));
            gOFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace + Lsesize));
        }
        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS*)(params.workSpace + Lsesize + Losize));
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP*)(params.workSpace + Lsesize + Losize + mm1OutSize));
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer(
            (__gm__ ElementOTmp*)(params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize));
        GM_ADDR updateWorkspace = params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize + mm2OutSize;
        AscendC::GlobalTensor<ElementOTmp> gOUpdate;
        gOUpdate.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOTmp*>(updateWorkspace));
        AscendC::GlobalTensor<ElementSink> gSink;
        gSink.SetGlobalBuffer((__gm__ ElementSink*)(params.sink));

        GlobalTensorBundle globalTensors{
            gQ,     gK,   gV, gPseShift, gMask, gBlockTable, gActualQseqlen, gActualKvseqlen, gO, gLse,
            gLseFD, gOFD, gS, gP,        gOTmp, gOUpdate,    gSink};

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        totalQTokens = static_cast<uint32_t>(gActualQseqlen.GetValue(batch - 1));
        bool packedDecodeShape = false;
        bool legacyCacheShape = false;
        uint32_t sharedKvSequences = 1;
        uint32_t sharedKvGroups = 0;
        uint32_t sharedKvSplits = 0;
        uint32_t sharedKvLength = 0;
        uint32_t sharedKvPrefixStacks = 0;
        bool sharedKvHasTail = false;
        bool mixedKvLengths = false;
#if !defined(ASCENDC_OOM)
        if constexpr (FIXED_SHAPE_KV_BYPASS_SUPPORTED) {
            packedDecodeShape = maskType == 0U && totalQTokens == FIXED_BATCH && batch == FIXED_BATCH &&
                qHeads == FIXED_HEADS && kvHeads == 1 && embed == 256 && embedV == 256 &&
                pagedBlockSize == FIXED_PAGE_SIZE && maxNumBlocksPerBatch >= MIN_STREAMING_KV_TOKENS / FIXED_PAGE_SIZE;
            legacyCacheShape = fATilingData->numBlocks == 3744 && maxNumBlocksPerBatch == 2049;
        }
        if constexpr (SHARED_KV_SUPPORTED) {
            // OUpdate uses one tile per launched AIC. The tiler reserves three per platform AIC.
            const uint64_t updateBytes = static_cast<uint64_t>(coreNum) * WORKSPACE_BLOCK_SIZE_DB * sizeof(ElementOTmp);
            const uint64_t lseBytes = static_cast<uint64_t>(coreNum + 1) * FIXED_QUERY_ROWS * sizeof(ElementLse);
            const uint64_t outputBytes = lseBytes * embedV;
            const uint64_t requiredBytes =
                updateBytes + lseBytes + outputBytes + (coreNum + 1) * PAGE_MATCH_BUFFER_BYTES - 1;
            // Both the A2 and A3 mixed kernels launch two AIVs per AIC.
            // A private tail can assign one sequence to each AIC.
            if (packedDecodeShape && coreNum >= FIXED_BATCH && fATilingData->UpdateSize >= requiredBytes) {
                GM_ADDR sharedLse = updateWorkspace + updateBytes;
                GM_ADDR sharedOutput = sharedLse + lseBytes;
                // The split-LSE prefix can leave the workspace offset by half a cache line.
                const auto matchAddress = NpuArch::Detail::Alignment::RoundUp<PAGE_MATCH_BUFFER_BYTES>(
                    reinterpret_cast<uint64_t>(sharedOutput + outputBytes));
                const uint32_t match = GetSharedKvSequences(gActualQseqlen, gActualKvseqlen, gBlockTable,
                                                             reinterpret_cast<GM_ADDR>(matchAddress), legacyCacheShape);
                const uint32_t maxKvLength = match >> SHARED_KV_LENGTH_SHIFT;
                mixedKvLengths = maxKvLength != 0;
                sharedKvPrefixStacks = (match >> SHARED_KV_MODE_BITS) & SHARED_KV_PREFIX_MASK;
                sharedKvHasTail = sharedKvPrefixStacks != 0;
                sharedKvSequences = match & ((1U << SHARED_KV_MODE_BITS) - 1U);
                if (sharedKvSequences > 1) {
                    // Use the launched core count so the same split covers 20 AICs on A2 and 24 on A3.
                    sharedKvGroups = FIXED_BATCH / sharedKvSequences;
                    sharedKvLength = mixedKvLengths ? maxKvLength :
                        static_cast<uint32_t>(gActualKvseqlen.GetValue(0));
                    sharedKvSplits = AscendC::Std::min(coreNum / sharedKvGroups, CombineScale::MAX_SHARED_KV_SPLITS);
                    gLseFD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementLse*>(sharedLse));
                    gOFD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementLse*>(sharedOutput));
                }
            }
        }
#endif
#ifdef __DAV_C220_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        uint32_t kDynNum = NpuArch::Detail::Alignment::RoundUp(embed, NUM_128);
        kDynNum = kDynNum < NUM_256 ? NUM_256 : kDynNum;
        uint32_t maxQKPL1Size = L1_MAX_SIZE - embedV * MAX_KV_STACK_LEN * sizeof(ElementV);
        uint32_t maxQL1Size = Q_TILE_CEIL * kDynNum * sizeof(ElementQ);
        uint32_t maxNDynNum =
            ((maxQKPL1Size - maxQL1Size) / kDynNum / sizeof(ElementV) / DOUBLE_BUFFER) / NUM_32 * NUM_32;

        uint32_t nDynNum = maxNDynNum < L1_MAX_N_NUM ? maxNDynNum : L1_MAX_N_NUM;
        nDynNum = L1_MAX_N_NUM % nDynNum != 0 ? NpuArch::Detail::Alignment::RoundDown((nDynNum - 1), NUM_32) : nDynNum;

        uint32_t L1_QK_SIZE = BlockMmadQK::L1TileShape::M * kDynNum * sizeof(ElementQ);
        blockMmadQK.init(resource, nDynNum, kDynNum, MAX_KV_STACK_LEN);
        uint32_t kPVDynNum = nDynNum * kDynNum / BlockMmadPV::L1TileShape::M;
        blockMmadPV.init(resource, nDynNum, kPVDynNum, MAX_KV_STACK_LEN, L1_QK_SIZE);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);

        epilogueOnlineSoftmax.init(resource, scaleValue);
        epilogueRescaleO.init(resource);
        epilogueInitOut.init(resource);

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        strideQ = static_cast<uint64_t>(qHeads * embed);
        strideO = static_cast<uint64_t>(qHeads * embedV);
        strideK = static_cast<uint64_t>(kvHeads * embed);
        strideV = static_cast<uint64_t>(kvHeads * embedV);
        embedRound = NpuArch::Detail::Alignment::RoundUp(embed, FaiKernel::BLOCK_SIZE);
        embedRoundV = NpuArch::Detail::Alignment::RoundUp(embedV, FaiKernel::BLOCK_SIZE);
        groupSize = qHeads / kvHeads;

#if defined(__DAV_C220_CUBE__) && !defined(ASCENDC_OOM)
        if constexpr (FIXED_SHAPE_KV_BYPASS_SUPPORTED) {
            if (packedDecodeShape && legacyCacheShape && sharedKvSequences == 1) {
                // Keep caching when the first two sequences have matching pages deep into their prefix.
                constexpr uint32_t probePage = MIN_STREAMING_KV_TOKENS / (2 * FIXED_PAGE_SIZE);
                const bool maySharePrefix = gBlockTable.GetValue(0) == gBlockTable.GetValue(maxNumBlocksPerBatch) &&
                    gBlockTable.GetValue(probePage) == gBlockTable.GetValue(maxNumBlocksPerBatch + probePage);
                bool streamKvCache = !maySharePrefix;
                for (uint32_t bIdx = 0; bIdx < batch && streamKvCache; ++bIdx) {
                    streamKvCache = gActualKvseqlen.GetValue(bIdx) >= MIN_STREAMING_KV_TOKENS;
                }
                if (streamKvCache) {
                    gK.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    gV.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    if constexpr (PAGED_VALUE_PREFETCH_ENABLED) {
                        usePagedValuePrefetch = valueBnStride == 0 || valueBnStride == BlockMmadPV::PREFETCH_PAGE_ELEMENTS;
                    }
                }
            }
        }
#endif

        if (sharedKvSequences > 1) {
            if constexpr (SHARED_KV_SUPPORTED) {
                const uint32_t stacks = NpuArch::Detail::Alignment::CeilDiv(sharedKvLength, MAX_KV_STACK_LEN);
                const uint32_t prefixStacks = sharedKvHasTail ? sharedKvPrefixStacks : stacks;
                const uint32_t tailStacks = stacks - prefixStacks;
#ifdef __DAV_C220_CUBE__
                // Amortize V page prefetch setup over a long private suffix.
                usePagedValuePrefetch = sharedKvSequences == SHARED_KV_SMALL_GROUP &&
                    tailStacks >= MIN_PREFETCH_TAIL_STACKS &&
                    (valueBnStride == 0 || valueBnStride == BlockMmadPV::PREFETCH_PAGE_ELEMENTS);
#endif
                const bool multiTail = tailStacks > 1;
                const uint32_t group = coreIdx / sharedKvSplits;
                const uint32_t split = coreIdx % sharedKvSplits;
                const bool hasPrefix = group < sharedKvGroups;
                const bool hasTail = multiTail ? (hasPrefix && split < sharedKvSequences) :
                    (sharedKvHasTail && coreIdx < FIXED_BATCH);
                const uint32_t tailBatch = multiTail ? group * sharedKvSequences + split : coreIdx;
                uint32_t startPrefix = split * prefixStacks / sharedKvSplits;
                uint32_t endPrefix = (split + 1) * prefixStacks / sharedKvSplits;
                if (multiTail && hasPrefix) {
                    // Balance streaming work by giving fewer shared stacks to the tail owners.
                    const uint32_t unassigned = sharedKvSplits - sharedKvSequences;
                    const uint32_t maxWeight = unassigned == 0 ? tailStacks :
                        (prefixStacks - sharedKvSplits) / unassigned;
                    const uint32_t tailCost = NpuArch::Detail::Alignment::CeilDiv(
                        tailStacks * sharedKvGroups, 9U);
                    const uint32_t weight = AscendC::Std::min(tailCost, maxWeight);
                    const uint32_t work = prefixStacks + sharedKvSequences * weight;
                    startPrefix = split * work / sharedKvSplits -
                        AscendC::Std::min(split, sharedKvSequences) * weight;
                    endPrefix = (split + 1) * work / sharedKvSplits -
                        AscendC::Std::min(split + 1, sharedKvSequences) * weight;
                }
                GM_ADDR scratch = params.workSpace;
                gS.SetGlobalBuffer(reinterpret_cast<__gm__ ElementS*>(scratch));
                gP.SetGlobalBuffer(reinterpret_cast<__gm__ ElementP*>(scratch + mm1OutSize));
                gOTmp.SetGlobalBuffer(reinterpret_cast<__gm__ ElementOTmp*>(scratch + mm1OutSize + smOnlineOutSize));
                gOUpdate.SetGlobalBuffer(
                    reinterpret_cast<__gm__ ElementOTmp*>(scratch + mm1OutSize + smOnlineOutSize + mm2OutSize));
                // Compute the shared prefix and each sequence's private tail as separate softmax splits.
                for (uint32_t task = 0; task < hasPrefix + hasTail; ++task) {
                    const bool tail = !hasPrefix || task != 0;
                    const uint32_t batchIndex = tail ? tailBatch : group * sharedKvSequences;
                    const uint32_t rows = tail ? qHeads : sharedKvSequences * qHeads;
                    const uint32_t startStack = tail ? prefixStacks : startPrefix;
                    uint32_t taskLength = sharedKvLength;
                    if (mixedKvLengths) {
                        taskLength = tail ? static_cast<uint32_t>(gActualKvseqlen.GetValue(batchIndex)) :
                                           prefixStacks * MAX_KV_STACK_LEN;
                    }
                    const uint32_t endStack = tail ?
                        NpuArch::Detail::Alignment::CeilDiv(taskLength, MAX_KV_STACK_LEN) : endPrefix;
                    const uint64_t lseOffset = tail ? sharedKvSplits * FIXED_QUERY_ROWS + batchIndex * qHeads :
                                                     static_cast<uint64_t>(coreIdx) * rows;
                    runMainLoop<true>(coreIdx, batchIndex, 0, 0, true, startStack, endStack, lseOffset,
                                      lseOffset * embedV, globalTensors, pseQ, pseKv, rows, taskLength);
                }
            }
        } else if constexpr (IS_FD) {
            uint32_t startBIdx = fATilingData->coreInfo.startBIdx[coreIdx];
            uint32_t startN1Idx = fATilingData->coreInfo.startN1Idx[coreIdx];
            uint32_t startS1Idx = fATilingData->coreInfo.startS1Idx[coreIdx];
            uint32_t startS2Idx = fATilingData->coreInfo.startS2Idx[coreIdx];
            uint32_t endBIdx = fATilingData->coreInfo.endBIdx[coreIdx];
            uint32_t endN1Idx = fATilingData->coreInfo.endN1Idx[coreIdx];
            uint32_t endS1Idx = fATilingData->coreInfo.endS1Idx[coreIdx];
            uint32_t endS2Idx = fATilingData->coreInfo.endS2Idx[coreIdx];
            uint64_t gmOffsetLseFD = fATilingData->coreInfo.firstSplitKVTaskLseOffset[coreIdx];
            uint64_t gmOffsetOFD = fATilingData->coreInfo.firstSplitKVTaskOOffset[coreIdx];

            for (uint32_t BIdx = startBIdx; BIdx <= endBIdx; BIdx++) {
                uint32_t qSeqlenCur = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
                uint32_t kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                if constexpr (INPUT_LAYOUT == FaiKernel::inputLayout::TND) {
                    uint32_t prevQSeqlenSum =
                        (BIdx == 0) ? 0 : static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx - 1));
                    qSeqlenCur = qSeqlenCur - prevQSeqlenSum;
                    if constexpr (!PAGED_CACHE_FLAG) {
                        uint32_t prevKvSeqlenSum =
                            (BIdx == 0) ? 0 : static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx - 1));
                        kvSeqlenCur = kvSeqlenCur - prevKvSeqlenSum;
                    }
                }

                uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                uint32_t qNBlockNumPerGroupTmp = NpuArch::Detail::Alignment::CeilDiv(groupSize, curQNBlockTileTmp);
                uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                uint32_t curQSBlockNumTmp = NpuArch::Detail::Alignment::CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                uint32_t curKSBlockNumTmp =
                    NpuArch::Detail::Alignment::CeilDiv(kvSeqlenCur, GetKSBlockTile(kvSeqlenCur));

                int32_t stN1IdxNow = (BIdx == startBIdx) ? startN1Idx : 0;
                int32_t enN1IdxNow = (BIdx == endBIdx) ? endN1Idx : curQNBlockNumTmp - 1;

                for (int32_t n1Idx = stN1IdxNow; n1Idx <= enN1IdxNow; n1Idx++) {
                    int32_t stS1IdxNow = (BIdx == startBIdx && n1Idx == stN1IdxNow) ? startS1Idx : 0;
                    int32_t enS1IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow) ? endS1Idx : curQSBlockNumTmp - 1;

                    for (int32_t s1Idx = stS1IdxNow; s1Idx <= enS1IdxNow; s1Idx++) {
                        int32_t stS2IdxNow =
                            (BIdx == startBIdx && n1Idx == stN1IdxNow && s1Idx == stS1IdxNow) ? startS2Idx : 0;
                        int32_t enS2IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow) ?
                                                 endS2Idx :
                                                 curKSBlockNumTmp;

                        bool isSplitKV = (enS2IdxNow - stS2IdxNow) > 0 &&
                                         (enS2IdxNow - stS2IdxNow) < static_cast<int32_t>(curKSBlockNumTmp);

                        runMainLoop(coreIdx, BIdx, n1Idx, s1Idx, isSplitKV, stS2IdxNow, enS2IdxNow, gmOffsetLseFD,
                                    gmOffsetOFD, globalTensors, pseQ, pseKv);

                        if (isSplitKV) {
                            uint32_t qSBlockSizeTmp = (s1Idx == static_cast<int32_t>(curQSBlockNumTmp - 1U)) ?
                                                          (qSeqlenCur - s1Idx * curQSBlockTileTmp) :
                                                          curQSBlockTileTmp;
                            uint32_t qNBlockIdxCurGroupTmp = n1Idx % qNBlockNumPerGroupTmp;
                            uint32_t qNBlockSizeTmp = (qNBlockIdxCurGroupTmp == (qNBlockNumPerGroupTmp - 1U)) ?
                                                          (groupSize - qNBlockIdxCurGroupTmp * curQNBlockTileTmp) :
                                                          curQNBlockTileTmp;
                            gmOffsetLseFD += qSBlockSizeTmp * qNBlockSizeTmp;
                            gmOffsetOFD += qSBlockSizeTmp * qNBlockSizeTmp * embedV;
                        }
                    }
                }
            }
        } else {
            for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += uint32_t(coreNum)) {
                uint32_t curBatchTmp = 0;
                uint32_t preTotalTaskNumTmp = 0;
                uint32_t curTotalTaskNumTmp = firstBatchTaskNum;

                while (taskIdx >= curTotalTaskNumTmp && curBatchTmp < batch - 1) {
                    ++curBatchTmp;
                    preTotalTaskNumTmp = curTotalTaskNumTmp;

                    uint32_t qSeqlenTmp = static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp));
                    uint32_t kvSeqlenTmp = static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp));
                    if constexpr (INPUT_LAYOUT == FaiKernel::inputLayout::TND) {
                        uint32_t prevQSeqlenSumTmp =
                            (curBatchTmp == 0) ? 0 : static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp - 1));
                        qSeqlenTmp = qSeqlenTmp - prevQSeqlenSumTmp;
                        if constexpr (!PAGED_CACHE_FLAG) {
                            uint32_t prevKvSeqlenSumTmp =
                                (curBatchTmp == 0) ? 0 :
                                                     static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp - 1));
                            kvSeqlenTmp = kvSeqlenTmp - prevKvSeqlenSumTmp;
                        }
                    }

                    uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenTmp, groupSize);
                    uint32_t qNBlockNumPerGroupTmp = NpuArch::Detail::Alignment::CeilDiv(groupSize, curQNBlockTileTmp);
                    uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                    uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenTmp);
                    uint32_t curQSBlockNumTmp = NpuArch::Detail::Alignment::CeilDiv(qSeqlenTmp, curQSBlockTileTmp);
                    curTotalTaskNumTmp += curQNBlockNumTmp * curQSBlockNumTmp;
                }

                uint32_t qSeqlenCur = static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp));
                uint32_t kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp));
                if constexpr (INPUT_LAYOUT == FaiKernel::inputLayout::TND) {
                    uint32_t prevQSeqlenSumCur =
                        (curBatchTmp == 0) ? 0 : static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp - 1));
                    qSeqlenCur = qSeqlenCur - prevQSeqlenSumCur;
                    if constexpr (!PAGED_CACHE_FLAG) {
                        uint32_t prevKvSeqlenSumCur =
                            (curBatchTmp == 0) ? 0 : static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp - 1));
                        kvSeqlenCur = kvSeqlenCur - prevKvSeqlenSumCur;
                    }
                }

                uint32_t curQNBlockTileCur = GetQNBlockTile(qSeqlenCur, groupSize);
                uint32_t qNBlockNumPerGroupCur = NpuArch::Detail::Alignment::CeilDiv(groupSize, curQNBlockTileCur);
                uint32_t curQNBlockNumCur = qNBlockNumPerGroupCur * kvHeads;

                uint32_t taskIdxCurBatch = taskIdx - preTotalTaskNumTmp;
                uint32_t qSBlockIdxCur = taskIdxCurBatch / curQNBlockNumCur;
                uint32_t qNBlockIdxCur = taskIdxCurBatch - qSBlockIdxCur * curQNBlockNumCur;

                runMainLoop(coreIdx, curBatchTmp, qNBlockIdxCur, qSBlockIdxCur, false, 0, 0, 0, 0, globalTensors, pseQ,
                            pseKv);
            }
        }

#ifdef __DAV_C220_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();

        if constexpr (IS_FD) {
            AscendC::SyncAll();
#ifdef __DAV_C220_VEC__
            CombineScale combineScale;
            combineScale.init(resource);
            if constexpr (SHARED_KV_SUPPORTED) {
                if (sharedKvSequences > 1) {
                    const typename CombineScale::SharedKvSplit sharedKv{
                        sharedKvGroups, sharedKvSequences * qHeads, sharedKvSplits, sharedKvHasTail};
                    combineScale.template operator()<true>(qHeads, 0, embedV, nullptr, gLseFD, gOFD, gO,
                                                           gActualQseqlen, true, false, gLse, sharedKv);
                    return;
                }
            }
            combineScale(qHeads, fATilingData->totalSplitNodeNum, embedV, &fATilingData->splitInfo, gLseFD, gOFD, gO,
                         gActualQseqlen, true, (LSE_MODE == Epilogue::LseMode::OUT_ONLY), gLse);
#endif
        }
    }

    template <bool PACKED_QUERIES = false>
    __aicore__ inline void runMainLoop(uint32_t coreIdx, uint32_t BIdx, uint32_t qNBlockIdx, uint32_t qSBlockIdx,
                                       bool isSplitKV, int32_t stS2IdxNow, int32_t enS2IdxNow, uint64_t gmOffsetLseFD,
                                       uint64_t gmOffsetOFD, GlobalTensorBundle& globalTensors, int64_t pseQ,
                                       int64_t pseKv, uint32_t packedQHeads = 0, uint32_t packedKvLength = 0)
    {
        auto& gQ = globalTensors.gQ;
        auto& gK = globalTensors.gK;
        auto& gV = globalTensors.gV;
        auto& gPseShift = globalTensors.gPseShift;
        auto& gMask = globalTensors.gMask;
        auto& gBlockTable = globalTensors.gBlockTable;
        auto& gActualQseqlen = globalTensors.gActualQseqlen;
        auto& gActualKvseqlen = globalTensors.gActualKvseqlen;
        auto& gO = globalTensors.gO;
        auto& gLse = globalTensors.gLse;
        auto& gLseFD = globalTensors.gLseFD;
        auto& gOFD = globalTensors.gOFD;
        auto& gS = globalTensors.gS;
        auto& gP = globalTensors.gP;
        auto& gOTmp = globalTensors.gOTmp;
        auto& gOUpdate = globalTensors.gOUpdate;
        auto& gSink = globalTensors.gSink;

        uint32_t qSeqlen = 1;
        uint32_t kvSeqlen = packedKvLength;
        uint32_t prevQSeqlenSum = 0;
        uint32_t prevKvSeqlenSum = 0;

        if constexpr (PACKED_QUERIES) {
            prevQSeqlenSum = BIdx;
        } else {
            qSeqlen = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
            kvSeqlen = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
            if constexpr (INPUT_LAYOUT == FaiKernel::inputLayout::TND) {
                prevQSeqlenSum = (BIdx == 0) ? 0 : static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx - 1));
                qSeqlen = qSeqlen - prevQSeqlenSum;
                if constexpr (!PAGED_CACHE_FLAG) {
                    prevKvSeqlenSum = (BIdx == 0) ? 0 : static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx - 1));
                    kvSeqlen = kvSeqlen - prevKvSeqlenSum;
                }
            }
        }

        uint64_t qBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQ;
        uint64_t kBOffset = 0;
        uint64_t vBOffset = 0;
        uint64_t blockBOffset = 0;
        if constexpr (!PAGED_CACHE_FLAG) {
            kBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideK;
            vBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideV;
        } else {
            blockBOffset = BIdx * static_cast<uint64_t>(maxNumBlocksPerBatch);
        }
        uint64_t oBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideO;
        uint64_t lseBOffset = static_cast<uint64_t>(prevQSeqlenSum) * qHeads;

        const uint32_t taskGroupSize = PACKED_QUERIES ? packedQHeads : groupSize;
        uint32_t taskQHeads = PACKED_QUERIES ? packedQHeads : qHeads;
        uint32_t curQNBlockTile = GetQNBlockTile(qSeqlen, taskGroupSize);
        uint32_t qNBlockNumPerGroup = NpuArch::Detail::Alignment::CeilDiv(taskGroupSize, curQNBlockTile);
        uint32_t curQSBlockTile = GetQSBlockTile(kvSeqlen);
        uint32_t curQSBlockNum = NpuArch::Detail::Alignment::CeilDiv(qSeqlen, curQSBlockTile);
        uint32_t curKSBlockNum = NpuArch::Detail::Alignment::CeilDiv(kvSeqlen, GetKSBlockTile(kvSeqlen));

        uint32_t qNBlockIdxCurGroup = qNBlockIdx % qNBlockNumPerGroup;
        uint32_t kvNIdx = qNBlockIdx / qNBlockNumPerGroup;
        uint32_t qNStartIdx = kvNIdx * taskGroupSize + qNBlockIdxCurGroup * curQNBlockTile;
        uint64_t lseTokenOffset = static_cast<uint64_t>(qSBlockIdx) * curQSBlockTile * qHeads;

        uint64_t gmOffsetQ = qBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQ +
                             static_cast<uint64_t>(qNStartIdx * embed);
        uint64_t gmOffsetK = kBOffset + static_cast<uint64_t>(kvNIdx * embed);
        uint64_t gmOffsetV = vBOffset + static_cast<uint64_t>(kvNIdx * embedV);
        uint64_t gmOffsetO = oBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideO +
                             static_cast<uint64_t>(qNStartIdx * embedV);
        if constexpr (PAGED_CACHE_FLAG && std::is_same_v<LayoutK, layout::nZ>) {
            gmOffsetK = kBOffset + kvNIdx * embed * pagedBlockSize;
        } else if constexpr (PAGED_CACHE_FLAG && BNBD_FLAG) {
            // BNBD layout: (numBlocks, kvHeads, blockSize, D), head offset = kvNIdx * blockSize * D
            gmOffsetK = kBOffset + kvNIdx * embed * pagedBlockSize;
        }
        if constexpr (PAGED_CACHE_FLAG && std::is_same_v<LayoutV, layout::zN>) {
            gmOffsetV = vBOffset + kvNIdx * embedV * pagedBlockSize;
        } else if constexpr (PAGED_CACHE_FLAG && BNBD_FLAG) {
            gmOffsetV = vBOffset + kvNIdx * embedV * pagedBlockSize;
        }
        uint64_t gmOffsetLse = lseBOffset + static_cast<uint64_t>(lseTokenOffset + qNStartIdx);
        uint64_t gmOffsetSink = qNStartIdx;

        uint32_t qSBlockSize =
            (qSBlockIdx == (curQSBlockNum - 1U)) ? (qSeqlen - qSBlockIdx * curQSBlockTile) : curQSBlockTile;
        uint32_t qNBlockSize = (qNBlockIdxCurGroup == (qNBlockNumPerGroup - 1U)) ?
                                   (taskGroupSize - qNBlockIdxCurGroup * curQNBlockTile) :
                                   curQNBlockTile;

        int64_t noSkipKvS = static_cast<int64_t>(kvSeqlen);
        uint32_t kvSLoopNumTotal = 0;
        uint32_t startIdx = 0;
        int32_t preTokenStartLen = 0;
        int32_t preTokenEndLen = 0;
        int32_t nextTokenStartLen = 0;
        int32_t nextTokenEndLen = 0;
        bool notPreMask = true;
        bool notNextMask = true;
        int32_t delStartRow = 0;
        int32_t delEndRow = qSeqlen;
        bool startsWithMaskTile = false;
        bool startsWithMaskThenNomaskFlag = false;
        if constexpr (PACKED_QUERIES) {
            kvSLoopNumTotal = NpuArch::Detail::Alignment::CeilDiv(kvSeqlen, MAX_KV_STACK_LEN);
        } else if constexpr (IS_FD) {
            noSkipKvS = kvSeqlen;
            if (maskType != 0U) {
                int64_t diffS = kvSeqlen - qSeqlen;
                diffS = (diffS < 0) ? 0 : diffS;
                noSkipKvS = (qSBlockIdx + 1U) * curQSBlockTile + diffS;
                noSkipKvS = AscendC::Std::min(static_cast<int64_t>(kvSeqlen), noSkipKvS);
            }
            kvSLoopNumTotal = NpuArch::Detail::Alignment::CeilDiv(static_cast<uint32_t>(noSkipKvS), MAX_KV_STACK_LEN);
        } else {
            if (maskType != 0U && sparseMode != 4U && maskType != 4U) {
                int64_t diffS = kvSeqlen - qSeqlen;
                diffS = (diffS < 0) ? 0 : diffS;
                noSkipKvS = (qSBlockIdx + 1U) * curQSBlockTile + diffS;
                noSkipKvS = AscendC::Std::min(static_cast<int64_t>(kvSeqlen), noSkipKvS);
                kvSLoopNumTotal = NpuArch::Detail::Alignment::CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
            } else if (maskType != 0U && sparseMode == 4U) {
                int32_t leftPointPreToken = kvSeqlen;
                int32_t leftPointNextToken = 0;
                if (preToken < 0 && preToken * (-1) >= qSeqlen) {
                    startIdx = kvSeqlen / MAX_KV_STACK_LEN + 1;
                } else if (preToken != SPARSE_MODE_INT_MAX) {
                    leftPointPreToken = kvSeqlen - qSeqlen - preToken;
                    preTokenStartLen = qSBlockIdx * curQSBlockTile + leftPointPreToken;
                    preTokenEndLen = qSBlockIdx * curQSBlockTile + qSBlockSize + leftPointPreToken;
                    startIdx = AscendC::Std::max(static_cast<int32_t>(0), preTokenStartLen) /
                               static_cast<int32_t>(MAX_KV_STACK_LEN);
                    notPreMask = false;
                } else {
                    startIdx = 0;
                }
                if (nextToken < 0 && nextToken * (-1) >= kvSeqlen) {
                    kvSLoopNumTotal = 0;
                } else if (nextToken != SPARSE_MODE_INT_MAX) {
                    leftPointNextToken = kvSeqlen - qSeqlen + nextToken;
                    nextTokenStartLen = qSBlockIdx * curQSBlockTile + leftPointNextToken;
                    nextTokenEndLen = qSBlockIdx * curQSBlockTile + qSBlockSize + leftPointNextToken;
                    noSkipKvS = AscendC::Std::min(
                        static_cast<int32_t>(kvSeqlen),
                        NpuArch::Detail::Alignment::RoundUp(nextTokenEndLen, static_cast<int32_t>(MAX_KV_STACK_LEN)));
                    noSkipKvS = noSkipKvS <= 0 ? kvSeqlen : noSkipKvS;
                    kvSLoopNumTotal =
                        NpuArch::Detail::Alignment::CeilDiv(static_cast<uint32_t>(noSkipKvS), MAX_KV_STACK_LEN);
                    notNextMask = false;
                } else {
                    noSkipKvS = kvSeqlen;
                    kvSLoopNumTotal =
                        NpuArch::Detail::Alignment::CeilDiv(static_cast<uint32_t>(noSkipKvS), MAX_KV_STACK_LEN);
                }
                if (preTokenEndLen > static_cast<int32_t>(kvSeqlen) && preToken != SPARSE_MODE_INT_MAX) {
                    delStartRow = kvSeqlen - leftPointPreToken;
                } else if (nextTokenStartLen < 0 && nextToken != SPARSE_MODE_INT_MAX) {
                    delEndRow = -leftPointNextToken;
                }
            } else {
                kvSLoopNumTotal = NpuArch::Detail::Alignment::CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
            }
        }

        uint32_t kvStart = 0;
        uint32_t kvEnd = kvSLoopNumTotal;
        if constexpr (PACKED_QUERIES) {
            kvStart = stS2IdxNow;
            kvEnd = enS2IdxNow;
        } else if constexpr (IS_FD) {
            kvStart = stS2IdxNow;
            kvEnd = (enS2IdxNow == static_cast<int32_t>(curKSBlockNum)) ? kvSLoopNumTotal : enS2IdxNow;
        } else {
            kvStart = startIdx;
            kvEnd = kvSLoopNumTotal;
        }

        uint32_t rowNum = qSBlockSize * qNBlockSize;
        int32_t stackSeqCount = 0;
        uint32_t preKVNum = PRE_LAUNCH;
        uint32_t blockStackNum = (MAX_KV_STACK_LEN - 1 + pagedBlockSize) / pagedBlockSize;
        uint32_t stackSeqTile = MAX_KV_STACK_LEN;
        uint32_t stackSeqTilePad = MAX_KV_STACK_LEN;
        bool isLastStackTile = false;

#ifdef __DAV_C220_VEC__
        if (kvSLoopNumTotal <= 0 || startIdx >= kvSLoopNumTotal) {
            LayoutO layoutO(qSeqlen, embed * qHeads);
            LayoutLse layoutLse(totalQTokens, qHeads);
            epilogueInitOut(gO[gmOffsetO], gLse[gmOffsetLse], layoutO, layoutLse, qSBlockSize, qNBlockSize);
        }
#endif
#ifdef __DAV_C220_CUBE__
        const bool prefetchValuePages = PAGED_VALUE_PREFETCH_ENABLED && usePagedValuePrefetch &&
            rowNum == BlockMmadPV::PREFETCH_QUERY_ROWS &&
            noSkipKvS % BlockMmadPV::KV_SPLIT_SIZE == 0;
        LayoutQ layoutQTemp(rowNum, embed);
        LayoutK layoutKTemp(strideK, stackSeqTile);
        LayoutV layoutVTemp(stackSeqTile, strideV);
        uint32_t kRow = strideK;
        uint32_t kCol = stackSeqTile;
        uint32_t vRow = stackSeqTile;
        uint32_t vCol = strideV;
        if constexpr (PAGED_CACHE_FLAG && std::is_same_v<LayoutK, layout::nZ>) {
            kRow = blockStackNum * strideK;
            kCol = pagedBlockSize;
            layoutKTemp = LayoutK::template MakeLayout<ElementK>(kRow, kCol);
        } else if constexpr (PAGED_CACHE_FLAG && BNBD_FLAG) {
            // BNBD: token stride within a block is embed (head selected via gmOffsetK)
            kRow = embed;
            kCol = stackSeqTile;
            layoutKTemp = LayoutK(kRow, kCol);
        }
        if constexpr (PAGED_CACHE_FLAG && std::is_same_v<LayoutV, layout::zN>) {
            vRow = pagedBlockSize;
            vCol = blockStackNum * strideV;
            layoutVTemp = LayoutV::template MakeLayout<ElementV>(vRow, vCol);
        } else if constexpr (PAGED_CACHE_FLAG && BNBD_FLAG) {
            vRow = stackSeqTile;
            vCol = embedV;
            layoutVTemp = LayoutV(vRow, vCol);
        }
        blockMmadQK.resetBlockStart(kvStart, pagedBlockSize);
        blockMmadPV.resetBlockStart(kvStart, pagedBlockSize);
        blockMmadQK.loadQGM(gQ[gmOffsetQ], layoutQTemp, rowNum, qNBlockSize, taskQHeads);
#endif
        for (uint32_t kvSIdx = kvStart; kvSIdx < kvEnd + preKVNum; kvSIdx++) {
            if (kvSIdx < kvEnd) {
                if (kvSIdx + 1 > kvSLoopNumTotal - 1U) {
                    stackSeqTile = noSkipKvS - kvSIdx * MAX_KV_STACK_LEN;
                } else {
                    stackSeqTile = MAX_KV_STACK_LEN;
                }
                isLastStackTile = (kvSIdx + 1) >= kvSLoopNumTotal;
                uint32_t curStackTileMod = stackSeqCount % (PRE_LAUNCH + 1U);
                uint64_t gmOffsetS = static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1U) +
                                     static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;
                GemmCoord actualBlockShapeQK{rowNum, stackSeqTile, embed};
                LayoutS layOutS(rowNum, stackSeqTile, stackSeqTilePad);
#ifdef __DAV_C220_CUBE__
                if constexpr (PAGED_CACHE_FLAG) {
                    blockMmadQK(gQ[gmOffsetQ], gK[gmOffsetK], gS[gmOffsetS], gBlockTable[blockBOffset], layoutQTemp,
                                layoutKTemp, layOutS, actualBlockShapeQK, kvSIdx, kvSLoopNumTotal, pagedBlockSize,
                                strideK, keyBnStride);
                } else {
                    blockMmadQK(gQ[gmOffsetQ], gK[gmOffsetK], gS[gmOffsetS], gBlockTable, layoutQTemp, layoutKTemp,
                                layOutS, actualBlockShapeQK, kvSIdx, kvSLoopNumTotal, pagedBlockSize, strideK,
                                keyBnStride);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutP layOutP(rowNum, stackSeqTile, stackSeqTilePad);
                LayoutMask layOutMask(COMP_TRIU_MASK_DIM_LEN, COMP_TRIU_MASK_DIM_LEN);
                LayoutQ layOutFullMask(pseQ, pseKv);
                uint64_t gmOffsetP = gmOffsetS;
                uint32_t kvSStartIdx = kvSIdx * MAX_KV_STACK_LEN;
                uint32_t kvSEndIdx = kvSStartIdx + stackSeqTile;
                if constexpr (MASK_TYPE == FaiKernel::MaskType::MASK_CAUSAL) {
                    uint32_t triUp = noSkipKvS - qSBlockSize;
                    uint32_t triDown = noSkipKvS;
                    bool doTriUMask = triUp < kvSEndIdx - 1;
                    if (doTriUMask) {
                        if constexpr (IS_FD) {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], gMask, layOutP,
                                                  layOutS, layOutMask, actualBlockShapeQK, (stackSeqCount == 0),
                                                  qSBlockSize, qNBlockSize, curStackTileMod, qkReady, triUp, triDown,
                                                  kvSStartIdx, kvSEndIdx, isLastStackTile, isSplitKV);
                        } else {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], gMask, layOutP,
                                                  layOutS, layOutMask, actualBlockShapeQK, (stackSeqCount == 0),
                                                  qSBlockSize, qNBlockSize, curStackTileMod, qkReady, triUp, triDown,
                                                  kvSStartIdx, kvSEndIdx, isLastStackTile, false);
                        }
                    } else {
                        uint32_t noMaskStackSeqNum = (triUp + 1) / MAX_KV_STACK_LEN;
                        Arch::CrossCoreWaitFlag(qkReady);
                        if constexpr (IS_FD) {
                            int32_t localLastNoMaskStackId = (int32_t)(noMaskStackSeqNum - 1) - kvStart;
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], layOutP, layOutS,
                                                  actualBlockShapeQK, (stackSeqCount == 0),
                                                  (stackSeqCount == localLastNoMaskStackId), qSBlockSize, qNBlockSize,
                                                  curStackTileMod, isLastStackTile, isSplitKV, false,
                                                  startsWithMaskThenNomaskFlag);
                        } else {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], layOutP, layOutS,
                                                  actualBlockShapeQK, (stackSeqCount == 0),
                                                  (stackSeqCount == noMaskStackSeqNum - 1), qSBlockSize, qNBlockSize,
                                                  curStackTileMod, isLastStackTile, false, false,
                                                  startsWithMaskThenNomaskFlag);
                        }
                    }
                } else if constexpr (MASK_TYPE == FaiKernel::MaskType::MASK_SWA) {
                    if constexpr (!IS_FD) {
                        bool doTriUPreMask = (sparseMode != 4 || notPreMask) ?
                                                 false :
                                                 (preTokenStartLen >= kvSStartIdx && preTokenStartLen < kvSEndIdx) ||
                                                     (preTokenEndLen > kvSStartIdx && preTokenEndLen <= kvSEndIdx) ||
                                                     (preTokenStartLen <= kvSStartIdx && preTokenEndLen >= kvSEndIdx);
                        bool doTriUNextMask =
                            (sparseMode != 4 || notNextMask) ?
                                false :
                                (nextTokenStartLen >= kvSStartIdx && nextTokenStartLen < kvSEndIdx) ||
                                    (nextTokenEndLen > kvSStartIdx && nextTokenEndLen <= kvSEndIdx) ||
                                    (nextTokenStartLen <= kvSStartIdx && nextTokenEndLen >= kvSEndIdx);
                        bool doTriUMask = (doTriUPreMask || doTriUNextMask);
                        if (doTriUMask) {
                            startsWithMaskTile = true;
                            startsWithMaskThenNomaskFlag = true;
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], gMask, layOutP,
                                                  layOutS, layOutMask, actualBlockShapeQK, (stackSeqCount == 0),
                                                  qSBlockSize, qNBlockSize, curStackTileMod, qkReady, kvSStartIdx,
                                                  doTriUPreMask, doTriUNextMask, preTokenStartLen, preTokenEndLen,
                                                  nextTokenStartLen, nextTokenEndLen, isLastStackTile);
                        } else {
                            bool isLastNoMaskStackTile = (nextTokenStartLen >= kvSeqlen) || (nextTokenStartLen < 0);
                            uint32_t kvSeqlenLimit = isLastNoMaskStackTile ? kvSeqlen : nextTokenStartLen;
                            uint32_t alignedKvSeqlenLimit =
                                isLastNoMaskStackTile ?
                                    NpuArch::Detail::Alignment::RoundUp(kvSeqlenLimit, MAX_KV_STACK_LEN) :
                                    NpuArch::Detail::Alignment::RoundDown(kvSeqlenLimit, MAX_KV_STACK_LEN);
                            uint32_t noMaskStackSeqNum =
                                (alignedKvSeqlenLimit - kvStart * MAX_KV_STACK_LEN) / MAX_KV_STACK_LEN;
                            Arch::CrossCoreWaitFlag(qkReady);
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], layOutP, layOutS,
                                                  actualBlockShapeQK, (stackSeqCount == 0),
                                                  (stackSeqCount == noMaskStackSeqNum - 1), qSBlockSize, qNBlockSize,
                                                  curStackTileMod, isLastStackTile, false, startsWithMaskTile,
                                                  startsWithMaskThenNomaskFlag);
                            startsWithMaskTile = false;
                        }
                    }
                } else if constexpr (MASK_TYPE == FaiKernel::MaskType::FULL_MASK) {
                    // pseShift 为按 TND 累计长度编址的全局表 [1,N,S1,S2]（pseShiftGlobal==1）时，行/列偏移需叠加
                    // 本 batch 的累计前缀；否则（单序列广播表 [1,N,S1,S2] 或 per-batch [B,N,S1,S2]）用局部偏移。
                    uint32_t rowOffer = qSBlockIdx * curQSBlockTile + (pseShiftGlobal ? prevQSeqlenSum : 0U);
                    uint32_t pseKvSStartIdx = kvSStartIdx + (pseShiftGlobal ? prevKvSeqlenSum : 0U);
                    if constexpr (!IS_FD) {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], gPseShift, layOutP,
                                              layOutS, layOutFullMask, actualBlockShapeQK, (stackSeqCount == 0),
                                              qSBlockSize, qNBlockSize, curStackTileMod, qkReady, rowOffer,
                                              pseKvSStartIdx, kvSEndIdx, qNStartIdx, (pseShiftByBatch ? BIdx : 0U),
                                              qHeads, pseQ, pseKv, isLastStackTile);
                    }
                } else {
                    Arch::CrossCoreWaitFlag(qkReady);
                    if constexpr (IS_FD) {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], layOutP, layOutS,
                                              actualBlockShapeQK, (stackSeqCount == 0), 0, qSBlockSize, qNBlockSize,
                                              curStackTileMod, isLastStackTile, isSplitKV, false);
                    } else {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gSink[gmOffsetSink], layOutP, layOutS,
                                              actualBlockShapeQK, (stackSeqCount == 0), 0, qSBlockSize, qNBlockSize,
                                              curStackTileMod, isLastStackTile, false, false,
                                              startsWithMaskThenNomaskFlag);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            }
            if (kvSIdx >= kvStart + preKVNum) {
                uint32_t nowkvSIdx = kvSIdx - preKVNum;
                if (nowkvSIdx + 1 > kvSLoopNumTotal - 1U) {
                    stackSeqTile = noSkipKvS - nowkvSIdx * MAX_KV_STACK_LEN;
                } else {
                    stackSeqTile = MAX_KV_STACK_LEN;
                }
                uint32_t curStackTileMod = (stackSeqCount - PRE_LAUNCH) % (PRE_LAUNCH + 1U);
                uint64_t gmOffsetOTmp = static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1U) +
                                        static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;
                GemmCoord actualBlockShapePV{rowNum, embedV, stackSeqTile};
                LayoutOTmp layoutOTmp(rowNum, embedV, embedRoundV);
#ifdef __DAV_C220_CUBE__
                LayoutP layoutPTemp(rowNum, stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP = static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB * (PRE_LAUNCH + 1U) +
                                     static_cast<uint64_t>(curStackTileMod) * WORKSPACE_BLOCK_SIZE_DB;
                if constexpr (PAGED_CACHE_FLAG) {
                    blockMmadPV.template operator()<PAGED_VALUE_PREFETCH_ENABLED>(
                        gP[gmOffsetP], gV[gmOffsetV], gOTmp[gmOffsetOTmp], gBlockTable[blockBOffset],
                        layoutPTemp, layoutVTemp, layoutOTmp, actualBlockShapePV, nowkvSIdx, kvSLoopNumTotal,
                        pagedBlockSize, noSkipKvS, strideV, blockStackNum, softmaxReady, valueBnStride,
                        prefetchValuePages);
                } else {
                    blockMmadPV(gP[gmOffsetP], gV[gmOffsetV], gOTmp[gmOffsetOTmp], gBlockTable, layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, nowkvSIdx, kvSLoopNumTotal, pagedBlockSize,
                                noSkipKvS, strideV, blockStackNum, softmaxReady, valueBnStride);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutO layoutO(qSeqlen, embed * taskQHeads);
                LayoutUpdate layoutUpdate(rowNum, embed, embedRound);
                LayoutLse layoutLse(totalQTokens, qHeads);
                uint64_t gmOffsetUpdate = static_cast<uint64_t>(coreIdx) * WORKSPACE_BLOCK_SIZE_DB;
                Arch::CrossCoreWaitFlag(pvReady);

                if constexpr (IS_FD) {
                    LayoutLse layoutgmLse(qSBlockSize, qNBlockSize);
                    LayoutLse layoutgmLo(qSBlockSize, embed * qNBlockSize);
                    typename EpilogueRescaleO::SplitKVParams splitParams;
                    splitParams.isSplitkv = isSplitKV;
                    splitParams.packedQueries = PACKED_QUERIES;
                    splitParams.gCombineLse = gLseFD[gmOffsetLseFD];
                    splitParams.gCombineo = gOFD[gmOffsetOFD];
                    splitParams.layoutgmLse = &layoutgmLse;
                    splitParams.layoutgmLo = &layoutgmLo;

                    epilogueRescaleO(gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[gmOffsetLse],
                                     layoutO, layoutOTmp, layoutUpdate, layoutLse, actualBlockShapePV, qSBlockSize,
                                     qNBlockSize, (stackSeqCount - PRE_LAUNCH == 0), nowkvSIdx + 1 >= kvEnd,
                                     curStackTileMod, delStartRow, delEndRow, qSeqlen, qSBlockIdx, curQNBlockTile,
                                     splitParams);
                } else {
                    epilogueRescaleO(gO[gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[gmOffsetLse],
                                     layoutO, layoutOTmp, layoutUpdate, layoutLse, actualBlockShapePV, qSBlockSize,
                                     qNBlockSize, (stackSeqCount - PRE_LAUNCH == 0), nowkvSIdx + 1 >= kvSLoopNumTotal,
                                     curStackTileMod, delStartRow, delEndRow, qSeqlen, qSBlockIdx, curQNBlockTile);
                }
#endif
            }
            stackSeqCount++;
        }
    }

private:
    static constexpr bool FIXED_SHAPE_KV_BYPASS_SUPPORTED =
        IS_FD && PAGED_CACHE_FLAG && INPUT_LAYOUT == FaiKernel::inputLayout::TND &&
        MASK_TYPE == FaiKernel::MaskType::NO_MASK && LSE_MODE == Epilogue::LseMode::NONE &&
        std::is_same_v<ElementQ, bfloat16_t> && std::is_same_v<ElementK, bfloat16_t>;
    static constexpr bool PAGED_VALUE_PREFETCH_ENABLED = FIXED_SHAPE_KV_BYPASS_SUPPORTED &&
        BlockMmadPV::PAGED_VALUE_PREFETCH_SUPPORTED && MAX_KV_STACK_LEN == BlockMmadPV::KV_BASE_BLOCK;
    static constexpr bool SHARED_KV_SUPPORTED = PAGED_VALUE_PREFETCH_ENABLED &&
        SINK_MODE == Epilogue::SinkMode::DISABLE && std::is_same_v<ElementOTmp, float> &&
        std::is_same_v<ElementLse, float> && std::is_same_v<ElementO, bfloat16_t>;
    static constexpr uint32_t FIXED_BATCH = 16;
    static constexpr uint32_t FIXED_HEADS = 8;
    static constexpr uint32_t FIXED_QUERY_ROWS = FIXED_BATCH * FIXED_HEADS;
    static constexpr uint32_t FIXED_PAGE_SIZE = 128;
    static constexpr uint32_t MIN_PREFETCH_TAIL_STACKS = 9;
    static constexpr uint32_t MIN_STREAMING_KV_TOKENS = 16384;
    static constexpr uint32_t SHARED_KV_SMALL_GROUP = 4;
    static constexpr uint32_t SHARED_KV_LARGE_GROUP = 2 * SHARED_KV_SMALL_GROUP;

    static constexpr uint32_t SHARED_KV_GROUPS = FIXED_BATCH / SHARED_KV_SMALL_GROUP;
    static constexpr uint32_t SHARED_KV_PEER_ROWS = SHARED_KV_SMALL_GROUP - 1;
    static constexpr uint32_t INTRA_GROUP_MATCHES = SHARED_KV_GROUPS * SHARED_KV_PEER_ROWS;
    static constexpr uint32_t PAGE_MATCH_SLOTS = INTRA_GROUP_MATCHES + SHARED_KV_GROUPS - 1;
    static constexpr uint32_t PAGE_MATCH_BUFFER_BYTES = 64;
    static_assert(INTRA_GROUP_MATCHES * sizeof(float) % sizeof(uint64_t) == 0);
    static_assert(PAGE_MATCH_SLOTS * sizeof(float) <= PAGE_MATCH_BUFFER_BYTES);

    static constexpr uint32_t LOCAL_PAGE_MATCH_LIMIT = 512;
    static constexpr uint32_t SHARED_KV_MODE_BITS = 5;
    static constexpr uint32_t SHARED_KV_PREFIX_BITS = 8;
    static constexpr uint32_t SHARED_KV_PREFIX_MASK = (1U << SHARED_KV_PREFIX_BITS) - 1;
    static constexpr uint32_t SHARED_KV_LENGTH_SHIFT = SHARED_KV_MODE_BITS + SHARED_KV_PREFIX_BITS;
    static_assert((LOCAL_PAGE_MATCH_LIMIT * FIXED_PAGE_SIZE >> (32U - SHARED_KV_LENGTH_SHIFT)) == 0);
    static_assert(LOCAL_PAGE_MATCH_LIMIT / (512 / FIXED_PAGE_SIZE) <= SHARED_KV_PREFIX_MASK);
    static constexpr uint32_t PAGE_IDS_PER_BLOCK = 32 / sizeof(int32_t);
    static_assert(2 * FIXED_BATCH * sizeof(int64_t) +
                      (2 * FIXED_BATCH - 1) * LOCAL_PAGE_MATCH_LIMIT * sizeof(int32_t) <= ArchTag::UB_SIZE);
    static constexpr uint32_t LOCAL_PAGE_MATCH_READY_ID = 4;
    static constexpr uint32_t LOCAL_PAGE_MATCH_READ_ID = 5;

    __aicore__ inline uint32_t GetLocalSharedKvSequences(
        const AscendC::GlobalTensor<int64_t>& actualQ, const AscendC::GlobalTensor<int64_t>& actualKv,
        const AscendC::GlobalTensor<int32_t>& table, GM_ADDR workspace, uint32_t pages, int64_t kvLength)
    {
        uint32_t core = AscendC::GetBlockIdx();
#ifdef __DAV_C220_VEC__
        core /= AscendC::GetSubBlockNum();
#endif
        // The AIV leader publishes one decision to its paired AIC and AIV.
        // Each mixed core owns a separate cache line in the workspace.
        AscendC::GlobalTensor<uint32_t> match;
        match.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace + core * PAGE_MATCH_BUFFER_BYTES));
#ifdef __DAV_C220_VEC__
        const bool leader = AscendC::GetSubBlockIdx() == 0;
        uint32_t result = 1;
        if (leader) {
            result = MatchLocalPageRows(actualQ, actualKv, table, pages, kvLength);
            auto out = resource.ubBuf.template GetBufferByByte<uint32_t>(0);
            out.SetValue(0, result);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(match, out, AscendC::DataCopyExtParams(1, sizeof(uint32_t), 0, 0, 0));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(LOCAL_PAGE_MATCH_READY_ID);
        AscendC::CrossCoreWaitFlag(LOCAL_PAGE_MATCH_READ_ID);
        if (leader) {
            return result;
        }
#else
        AscendC::CrossCoreWaitFlag(LOCAL_PAGE_MATCH_READY_ID);
#endif
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                         AscendC::DcciDst::CACHELINE_OUT>(match);
        const uint32_t mode = match.GetValue(0);
#ifdef __DAV_C220_CUBE__
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(LOCAL_PAGE_MATCH_READ_ID);
#endif
        return mode;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ inline bool PageRowsMatch(
        AscendC::LocalTensor<float> distance, AscendC::LocalTensor<float> scratch,
        AscendC::LocalTensor<float> maxDistance, uint32_t elements)
    {
        AscendC::ReduceMax<float>(maxDistance, distance, scratch, elements);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        return maxDistance.GetValue(0) == 0.0f;
    }

    __aicore__ inline uint32_t FirstPageMismatch(
        AscendC::LocalTensor<uint64_t> mask, uint32_t pages)
    {
        constexpr uint32_t PAGES_PER_WORD = 64;
        for (uint32_t start = 0; start < pages; start += PAGES_PER_WORD) {
            const uint64_t word = mask.GetValue(start / PAGES_PER_WORD);
            if (word != 0) {
                const uint64_t lowest = word & (0U - word);
                const uint32_t bit = PAGES_PER_WORD - 1U - AscendC::CountLeadingZero(lowest);
                return AscendC::Std::min(start + bit, pages);
            }
        }
        return pages;
    }

    __aicore__ inline uint32_t EncodePageMatch(
        uint32_t sequences, uint32_t mismatch, uint32_t pages, uint32_t mixedMaxLength, bool relaxed = false)
    {
        if (mixedMaxLength == 0 && mismatch == pages) {
            return sequences;
        }
        const uint32_t pagesPerStack = MAX_KV_STACK_LEN / pagedBlockSize;
        const uint32_t longestPages = mixedMaxLength == 0 ? pages :
            NpuArch::Detail::Alignment::CeilDiv(mixedMaxLength, pagedBlockSize);
        const uint32_t maxPrefix = (longestPages - 1) / pagesPerStack * pagesPerStack;
        const uint32_t requiredPrefix = relaxed ?
            NpuArch::Detail::Alignment::CeilDiv(maxPrefix * 2U, pagesPerStack * 3U) * pagesPerStack :
            (maxPrefix / PAGE_IDS_PER_BLOCK * 5U / 6U) * PAGE_IDS_PER_BLOCK;
        const uint32_t minPrefix = AscendC::Std::max(MIN_STREAMING_KV_TOKENS / pagedBlockSize, requiredPrefix);
        const uint32_t prefixStacks = mismatch / pagesPerStack;
        return prefixStacks * pagesPerStack >= minPrefix ?
            sequences | (prefixStacks << SHARED_KV_MODE_BITS) | (mixedMaxLength << SHARED_KV_LENGTH_SHIFT) : 1;
    }

    __aicore__ inline uint32_t FindPageMatch(
        AscendC::LocalTensor<float> distance, AscendC::LocalTensor<uint8_t> masks,
        uint32_t rowElements, uint32_t pages, bool commonFirstPage, bool pairedFirstPages,
        uint32_t mixedMaxLength)
    {
        // Compare adjacent rows within each group. The three group boundaries stay separate.
        for (uint32_t group = 0; group < SHARED_KV_GROUPS; ++group) {
            const uint32_t row = group * SHARED_KV_SMALL_GROUP * rowElements;
            AscendC::Max(distance[row], distance[row], distance[row + rowElements], rowElements);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t group = 0; group < SHARED_KV_GROUPS; ++group) {
            const uint32_t row = group * SHARED_KV_SMALL_GROUP * rowElements;
            AscendC::Max(distance[row], distance[row], distance[row + 2 * rowElements], rowElements);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(distance, distance, distance[4 * rowElements], rowElements);
        AscendC::Max(distance[8 * rowElements], distance[8 * rowElements], distance[12 * rowElements], rowElements);
        auto pairEdges = distance[3 * rowElements];
        auto allEdges = distance[7 * rowElements];
        if (commonFirstPage || pairedFirstPages) {
            AscendC::Max(pairEdges, pairEdges, distance[11 * rowElements], rowElements);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(distance, distance, distance[8 * rowElements], rowElements);
        if (commonFirstPage) {
            AscendC::Max(allEdges, allEdges, pairEdges, rowElements);
        }
        AscendC::PipeBarrier<PIPE_V>();

        constexpr uint32_t COMPARE_ELEMENTS = 64;
        constexpr uint32_t EDGE_MASK_OFFSET = LOCAL_PAGE_MATCH_LIMIT / 8;
        const uint32_t compareCount = NpuArch::Detail::Alignment::RoundUp(rowElements, COMPARE_ELEMENTS);
        AscendC::CompareScalar(masks, distance, 0.0f, AscendC::CMPMODE::GT, compareCount);
        if (commonFirstPage) {
            AscendC::CompareScalar(masks[EDGE_MASK_OFFSET], allEdges, 0.0f, AscendC::CMPMODE::GT, compareCount);
        }
        if (pairedFirstPages) {
            AscendC::CompareScalar(masks[2 * EDGE_MASK_OFFSET], pairEdges, 0.0f, AscendC::CMPMODE::GT, compareCount);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        const uint32_t inGroup = FirstPageMismatch(masks.template ReinterpretCast<uint64_t>(), pages);
        uint32_t allGroups = 0;
        if (commonFirstPage) {
            const uint32_t betweenGroups =
                FirstPageMismatch(masks[EDGE_MASK_OFFSET].template ReinterpretCast<uint64_t>(), pages);
            allGroups = AscendC::Std::min(inGroup, betweenGroups);
            const uint32_t global = EncodePageMatch(FIXED_BATCH, allGroups, pages, mixedMaxLength);
            if (global != 1) {
                return global;
            }
        }
        uint32_t pairedGroups = 0;
        if (pairedFirstPages) {
            const uint32_t betweenPairedGroups =
                FirstPageMismatch(masks[2 * EDGE_MASK_OFFSET].template ReinterpretCast<uint64_t>(), pages);
            pairedGroups = AscendC::Std::min(inGroup, betweenPairedGroups);
        }
        if (mixedMaxLength == 0 && inGroup == pages) {
            // Keep whole-row reuse when only the smaller groups match through the last page.
            return pairedGroups == pages ? SHARED_KV_LARGE_GROUP : SHARED_KV_SMALL_GROUP;
        }
        if (pairedFirstPages) {
            const uint32_t paired = EncodePageMatch(SHARED_KV_LARGE_GROUP, pairedGroups, pages, mixedMaxLength);
            if (paired != 1) {
                return paired;
            }
        }
        const uint32_t grouped = EncodePageMatch(SHARED_KV_SMALL_GROUP, inGroup, pages, mixedMaxLength);
        if (grouped != 1) {
            return grouped;
        }

        // Try a shorter prefix only after checking the longer sharing modes.
        if (commonFirstPage) {
            const uint32_t global = EncodePageMatch(FIXED_BATCH, allGroups, pages, mixedMaxLength, true);
            if (global != 1) {
                return global;
            }
        }
        if (pairedFirstPages) {
            const uint32_t paired = EncodePageMatch(SHARED_KV_LARGE_GROUP, pairedGroups, pages, mixedMaxLength, true);
            if (paired != 1) {
                return paired;
            }
        }
        return EncodePageMatch(SHARED_KV_SMALL_GROUP, inGroup, pages, mixedMaxLength, true);
    }

    __aicore__ inline uint32_t MatchLocalPageRows(
        const AscendC::GlobalTensor<int64_t>& actualQ, const AscendC::GlobalTensor<int64_t>& actualKv,
        const AscendC::GlobalTensor<int32_t>& table, uint32_t pages, int64_t kvLength)
    {
        constexpr uint32_t META_BYTES = FIXED_BATCH * sizeof(int64_t);
        auto qLens = resource.ubBuf.template GetBufferByByte<int64_t>(0);
        auto kvLens = resource.ubBuf.template GetBufferByByte<int64_t>(META_BYTES);
        auto tableRows = resource.ubBuf.template GetBufferByByte<int32_t>(2 * META_BYTES);
        const uint32_t rowBytes = pages * sizeof(int32_t);
        const uint32_t paddedBytes = NpuArch::Detail::Alignment::RoundUp(rowBytes, 32U);
        const uint32_t rowElements = paddedBytes / sizeof(int32_t);
        constexpr uint32_t pairs = FIXED_BATCH - 1;
        const uint32_t elements = pairs * rowElements;
        auto diff = resource.ubBuf.template GetBufferByByte<int32_t>(2 * META_BYTES + FIXED_BATCH * paddedBytes);
        auto maxDistance = resource.ubBuf.template GetBufferByByte<float>(0);
        const AscendC::DataCopyExtParams copy(
            FIXED_BATCH, rowBytes, (maxNumBlocksPerBatch - pages) * sizeof(int32_t), 0, 0);
        const AscendC::DataCopyPadExtParams<int32_t> pad(true, 0, rowElements - pages, 0);
        const AscendC::DataCopyExtParams copyLengths(1, META_BYTES, 0, 0, 0);
        const AscendC::DataCopyPadExtParams<int64_t> padLengths(false, 0, 0, 0);
        AscendC::DataCopyPad(qLens, actualQ, copyLengths, padLengths);
        AscendC::DataCopyPad(kvLens, actualKv, copyLengths, padLengths);
        AscendC::DataCopyPad(tableRows, table, copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int64_t minKvLength = kvLength;
        int64_t maxKvLength = kvLength;
        for (uint32_t b = 0; b < FIXED_BATCH; ++b) {
            if (qLens.GetValue(b) != b + 1) {
                return 1;
            }
            const int64_t length = kvLens.GetValue(b);
            minKvLength = AscendC::Std::min(minKvLength, length);
            maxKvLength = AscendC::Std::max(maxKvLength, length);
        }
        const uint32_t maxPages = AscendC::Std::min(LOCAL_PAGE_MATCH_LIMIT, maxNumBlocksPerBatch);
        if (minKvLength < MIN_STREAMING_KV_TOKENS || maxKvLength > maxPages * pagedBlockSize) {
            return 1;
        }
        const bool mixedKvLengths = minKvLength != maxKvLength;
        // Leave at least one token for every private tail when lengths differ.
        const uint32_t comparedPages = mixedKvLengths ?
            (minKvLength - 1) / MAX_KV_STACK_LEN * (MAX_KV_STACK_LEN / pagedBlockSize) : pages;
        const uint32_t groupStride = SHARED_KV_SMALL_GROUP * rowElements;
        const int32_t firstPage = tableRows.GetValue(0);
        const int32_t thirdGroupFirstPage = tableRows.GetValue(2 * groupStride);
        const bool matchingPairStarts = firstPage == tableRows.GetValue(groupStride) &&
            thirdGroupFirstPage == tableRows.GetValue(3 * groupStride);
        const bool commonFirstPage = matchingPairStarts && firstPage == thirdGroupFirstPage;
        const bool pairedFirstPages = matchingPairStarts;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Sub(diff, tableRows[rowElements], tableRows, elements);
        AscendC::PipeBarrier<PIPE_V>();
        auto distance = tableRows.template ReinterpretCast<float>();
        AscendC::Cast(distance, diff, AscendC::RoundMode::CAST_NONE, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(distance, distance, elements);
        AscendC::PipeBarrier<PIPE_V>();
        auto scratch = diff.template ReinterpretCast<float>();

        if (!mixedKvLengths && commonFirstPage && PageRowsMatch(distance, scratch, maxDistance, elements)) {
            return FIXED_BATCH;
        }
        return FindPageMatch(distance, diff.template ReinterpretCast<uint8_t>(), rowElements, comparedPages,
                             commonFirstPage, pairedFirstPages, mixedKvLengths ? static_cast<uint32_t>(maxKvLength) : 0);
    }
#endif

    __aicore__ inline uint32_t GetSharedKvSequences(
        const AscendC::GlobalTensor<int64_t>& actualQ, const AscendC::GlobalTensor<int64_t>& actualKv,
        const AscendC::GlobalTensor<int32_t>& table, GM_ADDR workspace, bool legacyCacheShape)
    {
        // The early exit is uniform across AICs and AIVs.
        if (table.GetValue(0) != table.GetValue(maxNumBlocksPerBatch)) {
            return 1;
        }
        const int64_t kvLength = actualKv.GetValue(0);
        if (actualQ.GetValue(0) != 1 || kvLength < MIN_STREAMING_KV_TOKENS ||
            kvLength > static_cast<int64_t>(maxNumBlocksPerBatch) * pagedBlockSize) {
            return 1;
        }

        const uint32_t pageCount = NpuArch::Detail::Alignment::CeilDiv(
            static_cast<uint32_t>(kvLength), pagedBlockSize);
        if (pageCount <= LOCAL_PAGE_MATCH_LIMIT) {
            return GetLocalSharedKvSequences(actualQ, actualKv, table, workspace, pageCount, kvLength);
        }
        // The long-row matcher copies entire active rows into UB. Its original shape bounds that allocation.
        if (!legacyCacheShape) {
            return 1;
        }

        AscendC::GlobalTensor<float> matches;
        matches.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
#ifdef __DAV_C220_VEC__
        const uint32_t check = AscendC::GetBlockIdx();
        if (check < PAGE_MATCH_SLOTS) {
            uint32_t reference = 0;
            uint32_t peer;
            bool matchingLengths = true;
            if (check < INTRA_GROUP_MATCHES) {
                reference = (check / SHARED_KV_PEER_ROWS) * SHARED_KV_SMALL_GROUP;
                const uint32_t peerInGroup = check % SHARED_KV_PEER_ROWS + 1;
                peer = reference + peerInGroup;
                matchingLengths = actualQ.GetValue(peer) == peer + 1 && actualKv.GetValue(peer) == kvLength;
                if (peerInGroup == 1 && reference != 0) {
                    matchingLengths &= actualQ.GetValue(reference) == reference + 1 &&
                                       actualKv.GetValue(reference) == kvLength;
                }
            } else {
                peer = (check - INTRA_GROUP_MATCHES + 1) * SHARED_KV_SMALL_GROUP;
            }
            auto flag = resource.ubBuf.template GetBufferByByte<float>(0);
            if (matchingLengths) {
                const uint32_t pages = NpuArch::Detail::Alignment::CeilDiv(
                    static_cast<uint32_t>(kvLength), pagedBlockSize);
                flag = MatchActivePageRows(table, reference, peer, pages);
            } else {
                AscendC::Duplicate(flag, 1.0f, 1);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(matches[check], flag, AscendC::DataCopyExtParams(1, sizeof(float), 0, 0, 0));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }
#endif
        AscendC::SyncAll<false>();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                         AscendC::DcciDst::CACHELINE_OUT>(matches);
        AscendC::GlobalTensor<uint64_t> matchPairs;
        matchPairs.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(workspace));
        constexpr uint32_t intraGroupPairs = INTRA_GROUP_MATCHES * sizeof(float) / sizeof(uint64_t);
        uint64_t intraGroupMismatch = 0;
        for (uint32_t i = 0; i < intraGroupPairs; ++i) {
            intraGroupMismatch |= matchPairs.GetValue(i);
        }
        if (intraGroupMismatch != 0) {
            return 1;
        }
        return (matchPairs.GetValue(intraGroupPairs) == 0 && matches.GetValue(PAGE_MATCH_SLOTS - 1) == 0.0f) ?
            FIXED_BATCH : SHARED_KV_SMALL_GROUP;
    }

#ifdef __DAV_C220_VEC__
    __aicore__ inline AscendC::LocalTensor<float> MatchActivePageRows(
        const AscendC::GlobalTensor<int32_t>& table, uint32_t reference, uint32_t peer, uint32_t pages)
    {
        const uint32_t rowBytes = pages * sizeof(int32_t);
        const uint32_t alignedRowBytes = NpuArch::Detail::Alignment::RoundUp(rowBytes, 32U);
        const uint32_t rowElements = alignedRowBytes / sizeof(int32_t);
        auto first = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        auto second = resource.ubBuf.template GetBufferByByte<int32_t>(alignedRowBytes);
        auto diff = resource.ubBuf.template GetBufferByByte<int32_t>(2 * alignedRowBytes);
        const AscendC::DataCopyExtParams copy(1, rowBytes, 0, 0, 0);
        const AscendC::DataCopyPadExtParams<int32_t> pad(true, 0, rowElements - pages, 0);
        AscendC::DataCopyPad(first, table[reference * maxNumBlocksPerBatch], copy, pad);
        AscendC::DataCopyPad(second, table[peer * maxNumBlocksPerBatch], copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Sub(diff, second, first, rowElements);
        AscendC::PipeBarrier<PIPE_V>();
        auto distance = second.template ReinterpretCast<float>();
        AscendC::Cast(distance, diff, AscendC::RoundMode::CAST_NONE, rowElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(distance, distance, rowElements);
        AscendC::PipeBarrier<PIPE_V>();
        auto maxDistance = diff.template ReinterpretCast<float>();
        AscendC::ReduceMax<float>(maxDistance, distance, first.template ReinterpretCast<float>(), rowElements);
        return maxDistance;
    }
#endif

    uint64_t mm1OutSize;
    uint64_t smOnlineOutSize;
    uint64_t mm2OutSize;
    uint32_t batch;
    uint32_t qHeads;
    uint32_t kvHeads;
    uint32_t embed;
    uint32_t embedV;
    uint32_t pagedBlockSize;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    uint32_t blockSize;
    uint32_t maskType;
    float scaleValue;
    uint32_t sparseMode;
    int64_t preToken;
    int64_t nextToken;
    int64_t pseQ;
    int64_t pseKv;
    uint32_t pseShiftByBatch;
    uint32_t pseShiftGlobal;
    uint32_t totalQTokens;

    uint64_t strideQ;
    uint64_t strideO;
    uint64_t strideK;
    uint64_t strideV;
    uint64_t keyBnStride;
    uint64_t valueBnStride;
    uint32_t embedRound;
    uint32_t embedRoundV;
    uint32_t groupSize;
#ifdef __DAV_C220_CUBE__
    bool usePagedValuePrefetch = false;
#endif

    Arch::Resource<ArchTag> resource;
    Arch::CrossCoreFlag qkReady{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady{PV_READY_ID};

    BlockMmadQK blockMmadQK;
    BlockMmadPV blockMmadPV;
    EpilogueRescaleO epilogueRescaleO;
    EpilogueInitOut epilogueInitOut;
    EpilogueOnlineSoftmax epilogueOnlineSoftmax;
};
} // namespace SplitFuse
#endif
