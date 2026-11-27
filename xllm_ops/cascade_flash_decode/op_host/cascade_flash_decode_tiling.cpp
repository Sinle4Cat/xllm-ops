/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "../op_kernel/cascade_flash_decode_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
inline uint64_t AlignUp512(uint64_t v) {
    return (v + 511ULL) & ~511ULL;
}
} // namespace

namespace optiling {
static ge::graphStatus CascadeFlashDecodeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* qShape = context->GetInputShape(0);
    const auto* btShape = context->GetInputShape(3);
    const auto* attrs = context->GetAttrs();
    if (qShape == nullptr || btShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& qStor = qShape->GetStorageShape();
    const auto& btStor = btShape->GetStorageShape();
    uint32_t bAct = static_cast<uint32_t>(qStor.GetDim(0));
    if (bAct == 0 || bAct > 64) {
        return ge::GRAPH_FAILED;
    }
    uint32_t btStride = static_cast<uint32_t>(btStor.GetDim(btStor.GetDimNum() - 1));

    const auto* gateDesc = context->GetOptionalInputDesc(5);
    uint32_t hasGate = (gateDesc != nullptr) ? 1U : 0U;

    const float* pScale = attrs->GetAttrPointer<float>(0);
    const int64_t* pSlOff = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* pSlStride = attrs->GetAttrPointer<int64_t>(2);
    float scale = (pScale != nullptr) ? *pScale : 0.0625f;
    uint32_t slOff = (pSlOff != nullptr) ? static_cast<uint32_t>(*pSlOff) : 0U;
    uint32_t slStride = (pSlStride != nullptr) ? static_cast<uint32_t>(*pSlStride) : 1U;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numAic = ascendcPlatform.GetCoreNumAic();
    if (numAic == 0U) numAic = 24U;
    if (numAic > 32U) numAic = 32U;

    uint32_t mAct = bAct * 8U;
    uint32_t mPad = ((mAct + 15U) / 16U) * 16U;
    uint32_t mSlotStride = bAct * 16U;

    uint64_t tilingKey = 1ULL;
    uint32_t mode = 0U;
    uint32_t s1BM = 16U;
    uint32_t s1QGroups = 1U;
    uint32_t maxGroupQt = 2U;
    if (bAct <= 2U) {
        tilingKey = 1ULL; mode = 0U; s1BM = 16U; s1QGroups = 1U; maxGroupQt = 2U;
    } else if (bAct <= 4U) {
        tilingKey = 1ULL; mode = 0U; s1BM = 32U; s1QGroups = 1U; maxGroupQt = 2U;
    } else if (bAct <= 16U) {
        tilingKey = 2ULL; mode = 1U; s1BM = 64U; s1QGroups = 1U; maxGroupQt = 2U;
    } else if (bAct <= 32U) {
        // 2D Split-Q x Split-KV on fastest Key2 <64,2,3,2> (KV_RING=3, P_UB_SLOTS=2, 1x HBM pass!)
        tilingKey = 2ULL; mode = 2U; s1BM = 64U;
        s1QGroups = (numAic >= 2U) ? 2U : 1U;
        maxGroupQt = 2U;
    } else {
        // B=33..64 (MTP3 C=16): 4 Q-groups x 6 KV-splits on Key2 <64,2,3,2>!
        // 1x HBM prefix read (4-way L2 broadcast) + 4x smaller oPart + 4x fewer Stage 1 splits!
        tilingKey = 2ULL; mode = 2U; s1BM = 64U;
        s1QGroups = (numAic >= 4U) ? 4U : 1U;
        maxGroupQt = 2U;
    }

    uint32_t s1KvSplits = numAic / s1QGroups;
    if (s1KvSplits == 0U) s1KvSplits = 1U;

    uint32_t s1NumTiles = (mAct + s1BM - 1U) / s1BM;
    uint32_t s1GroupTiles = (s1QGroups == 1U)
                                ? ((s1NumTiles < maxGroupQt) ? s1NumTiles : maxGroupQt)
                                : maxGroupQt;

    uint32_t tailSplits = 4U;
    if (bAct == 1U)       tailSplits = 4U;
    else if (bAct == 2U)  tailSplits = (numAic >= 2U) ? (numAic / 2U) : 1U;
    else if (bAct == 3U)  tailSplits = (numAic >= 3U) ? (numAic / 3U) : 1U;
    else if (bAct <= 16U) tailSplits = 8U;
    else                  tailSplits = 6U;

    constexpr uint32_t kMaxTotalSplits = 48U;
    if (s1KvSplits + tailSplits > kMaxTotalSplits) {
        tailSplits = (kMaxTotalSplits > s1KvSplits) ? (kMaxTotalSplits - s1KvSplits) : 1U;
    }
    uint32_t nSplits = s1KvSplits + tailSplits;

    uint64_t off = 0;
    uint64_t offOPart = off;
    off += AlignUp512(static_cast<uint64_t>(nSplits) * mPad * 256ULL * sizeof(float));
    uint64_t offMPart = off;
    off += AlignUp512(static_cast<uint64_t>(nSplits) * mSlotStride * sizeof(float));
    uint64_t offLPart = off;
    off += AlignUp512(static_cast<uint64_t>(nSplits) * mSlotStride * sizeof(float));
    uint64_t offWsS = off;
    off += AlignUp512(static_cast<uint64_t>(numAic) * 2ULL * s1BM * 256ULL * sizeof(float));
    uint64_t offWsP = off;
    off += AlignUp512(static_cast<uint64_t>(numAic) * 2ULL * s1BM * 256ULL * 2ULL);
    uint64_t offWsO = off;
    off += AlignUp512(static_cast<uint64_t>(numAic) * 2ULL * s1BM * 256ULL * sizeof(float));
    uint64_t offWsMeta = off;
    off += AlignUp512(static_cast<uint64_t>(numAic) * 256ULL * sizeof(int32_t));

    auto* tiling = context->GetTilingData<CascadeFlashDecodeTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->mode = mode;
    tiling->bAct = bAct;
    tiling->btStride = btStride;
    tiling->slOff = slOff;
    tiling->slStride = slStride;
    tiling->mPad = mPad;
    tiling->mSlotStride = mSlotStride;
    tiling->numAic = numAic;
    tiling->tailSplits = tailSplits;
    tiling->nSplits = nSplits;
    tiling->s1BM = s1BM;
    tiling->s1NumTiles = s1NumTiles;
    tiling->s1GroupTiles = s1GroupTiles;
    tiling->s1QGroups = s1QGroups;
    tiling->s1KvSplits = s1KvSplits;
    tiling->hasGate = hasGate;
    tiling->scale = scale;
    tiling->pad0 = 0U;
    tiling->offOPart = offOPart;
    tiling->offMPart = offMPart;
    tiling->offLPart = offLPart;
    tiling->offWsS = offWsS;
    tiling->offWsP = offWsP;
    tiling->offWsO = offWsO;
    tiling->offWsMeta = offWsMeta;

    size_t sysWsSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = static_cast<size_t>(off) + sysWsSize;

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(numAic);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CascadeFlashDecode).Tiling(CascadeFlashDecodeTilingFunc);
} // namespace optiling
