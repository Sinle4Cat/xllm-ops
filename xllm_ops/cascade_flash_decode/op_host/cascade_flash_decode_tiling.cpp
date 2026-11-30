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
#include <cstdio>
#include <limits>

namespace {
inline uint64_t AlignUp512(uint64_t v) {
    return (v + 511ULL) & ~511ULL;
}

inline bool ValidateKvCacheShape(const gert::Shape& s, int64_t& outNblk) {
    const size_t ndim = s.GetDimNum();
    if (ndim == 4U) {
        if (s.GetDim(1) != 128 || s.GetDim(2) != 1 || s.GetDim(3) != 256) {
            return false;
        }
    } else if (ndim == 3U) {
        if (s.GetDim(1) != 128 || s.GetDim(2) != 256) {
            return false;
        }
    } else {
        return false;
    }
    outNblk = s.GetDim(0);
    return outNblk >= 1 && outNblk <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}
} // namespace

namespace optiling {
static ge::graphStatus CascadeFlashDecodeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* qShape = context->GetInputShape(0);
    const auto* kShape = context->GetInputShape(1);
    const auto* vShape = context->GetInputShape(2);
    const auto* btShape = context->GetInputShape(3);
    const auto* slShape = context->GetInputShape(4);
    const auto* attrs = context->GetAttrs();
    if (qShape == nullptr || kShape == nullptr || vShape == nullptr ||
        btShape == nullptr || slShape == nullptr || attrs == nullptr) {
        std::fprintf(stderr, "[CascadeFlashDecode] missing required input shape or attrs\n");
        return ge::GRAPH_FAILED;
    }

    const auto& qStor = qShape->GetStorageShape();
    const auto& kStor = kShape->GetStorageShape();
    const auto& vStor = vShape->GetStorageShape();
    const auto& btStor = btShape->GetStorageShape();
    const auto& slStor = slShape->GetStorageShape();

    if (qStor.GetDimNum() != 3U ||
        qStor.GetDim(0) < 1 || qStor.GetDim(0) > 128 ||
        qStor.GetDim(1) != 8 || qStor.GetDim(2) != 256) {
        std::fprintf(stderr, "[CascadeFlashDecode] invalid query shape: expected [1..128, 8, 256]\n");
        return ge::GRAPH_FAILED;
    }
    const uint32_t bAct = static_cast<uint32_t>(qStor.GetDim(0));

    int64_t kNblk = 0;
    int64_t vNblk = 0;
    if (!ValidateKvCacheShape(kStor, kNblk) || !ValidateKvCacheShape(vStor, vNblk) || kNblk != vNblk) {
        std::fprintf(stderr, "[CascadeFlashDecode] invalid k_cache/v_cache shape: expected matching [Nblk>=1, 128, 1, 256]\n");
        return ge::GRAPH_FAILED;
    }

    if (btStor.GetDimNum() != 2U ||
        btStor.GetDim(0) < static_cast<int64_t>(bAct) ||
        btStor.GetDim(1) < 1 ||
        btStor.GetDim(1) > (std::numeric_limits<int32_t>::max() / 128)) {
        std::fprintf(stderr, "[CascadeFlashDecode] invalid block_table shape: expected [>=B, btStride>=1]\n");
        return ge::GRAPH_FAILED;
    }
    const uint32_t btStride = static_cast<uint32_t>(btStor.GetDim(1));

    const auto* gateDesc = context->GetOptionalInputDesc(5);
    const uint32_t hasGate = (gateDesc != nullptr) ? 1U : 0U;
    if (hasGate != 0U) {
        const auto* gateShape = context->GetOptionalInputShape(5);
        if (gateShape == nullptr) {
            std::fprintf(stderr, "[CascadeFlashDecode] missing optional gate shape\n");
            return ge::GRAPH_FAILED;
        }
        const auto& gStor = gateShape->GetStorageShape();
        if (gStor.GetDimNum() != 3U ||
            gStor.GetDim(0) != static_cast<int64_t>(bAct) ||
            gStor.GetDim(1) != 8 || gStor.GetDim(2) != 256) {
            std::fprintf(stderr, "[CascadeFlashDecode] invalid gate shape: expected [B, 8, 256]\n");
            return ge::GRAPH_FAILED;
        }
    }

    const float* pScale = attrs->GetAttrPointer<float>(0);
    const int64_t* pSlOff = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* pSlStride = attrs->GetAttrPointer<int64_t>(2);
    const float scale = (pScale != nullptr) ? *pScale : 0.0625f;
    const int64_t slOff64 = (pSlOff != nullptr) ? *pSlOff : 0;
    const int64_t slStride64 = (pSlStride != nullptr) ? *pSlStride : 1;
    const int64_t slElems = slStor.GetShapeSize();
    if (slElems <= 0 || slOff64 < 0 || slStride64 < 0 ||
        slOff64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        slStride64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        slOff64 >= slElems) {
        std::fprintf(stderr, "[CascadeFlashDecode] invalid seq_lens size=%lld or slOff=%lld/slStride=%lld\n",
                     static_cast<long long>(slElems), static_cast<long long>(slOff64),
                     static_cast<long long>(slStride64));
        return ge::GRAPH_FAILED;
    }
    if (bAct > 1U) {
        const int64_t maxSpan = slElems - 1 - slOff64;
        if (slStride64 > maxSpan / static_cast<int64_t>(bAct - 1U)) {
            std::fprintf(stderr, "[CascadeFlashDecode] seq_lens out of bounds: slOff=%lld, slStride=%lld, B=%u, elems=%lld\n",
                         static_cast<long long>(slOff64), static_cast<long long>(slStride64),
                         bAct, static_cast<long long>(slElems));
            return ge::GRAPH_FAILED;
        }
    }
    const uint32_t slOff = static_cast<uint32_t>(slOff64);
    const uint32_t slStride = static_cast<uint32_t>(slStride64);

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
        // B=33..128 (MTP3 C=12..32): dynamic 2D Split-Q (3..8 Q-groups) x Split-KV on Key2 <64,2,3,2>!
        // Each Q-group holds up to 2 x 64 = 128 rows (16 queries) in L1/UB with zero extra SRAM.
        // On 24-AIC: B=48->3x8, B=64->4x6, B=80->5x4, B=96->6x4, B=112->7x3, B=128->8x3!
        tilingKey = 2ULL; mode = 2U; s1BM = 64U;
        maxGroupQt = 2U;
        const uint32_t reqTiles = (mAct + s1BM - 1U) / s1BM;
        const uint32_t reqGroups = (reqTiles + maxGroupQt - 1U) / maxGroupQt;
        s1QGroups = (numAic >= reqGroups) ? reqGroups : 1U;
    }

    uint32_t s1KvSplits = numAic / s1QGroups;
    if (s1KvSplits == 0U) s1KvSplits = 1U;

    uint32_t s1NumTiles = (mAct + s1BM - 1U) / s1BM;
    uint32_t s1GroupTiles = (s1QGroups == 1U)
                                ? ((s1NumTiles < maxGroupQt) ? s1NumTiles : maxGroupQt)
                                : maxGroupQt;
    if (static_cast<uint64_t>(s1QGroups) * static_cast<uint64_t>(s1GroupTiles) < static_cast<uint64_t>(s1NumTiles)) {
        std::fprintf(stderr, "[CascadeFlashDecode] insufficient AIC cores (%u) to cover %u Q-tiles (s1QGroups=%u, s1GroupTiles=%u)\n",
                     numAic, s1NumTiles, s1QGroups, s1GroupTiles);
        return ge::GRAPH_FAILED;
    }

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
    off += AlignUp512(static_cast<uint64_t>(numAic) * 512ULL * sizeof(int32_t));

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
    tiling->numKvBlocks = static_cast<uint32_t>(kNblk);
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
