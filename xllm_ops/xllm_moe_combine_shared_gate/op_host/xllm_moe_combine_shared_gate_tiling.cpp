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

#include "../op_kernel/xllm_moe_combine_shared_gate_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdio>
#include <limits>

namespace optiling {
static ge::graphStatus XllmMoeCombineSharedGateTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* g2Shape = context->GetInputShape(0);
    const auto* idsShape = context->GetInputShape(1);
    const auto* probsShape = context->GetInputShape(2);
    if (g2Shape == nullptr || idsShape == nullptr || probsShape == nullptr) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] missing required input shape\n");
        return ge::GRAPH_FAILED;
    }

    const auto& g2Stor = g2Shape->GetStorageShape();
    const auto& idsStor = idsShape->GetStorageShape();
    const auto& probsStor = probsShape->GetStorageShape();

    if (g2Stor.GetDimNum() != 2U ||
        g2Stor.GetDim(0) < 0 ||
        g2Stor.GetDim(0) > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        g2Stor.GetDim(1) != 2048) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid g2 shape: expected [M>=0, 2048]\n");
        return ge::GRAPH_FAILED;
    }
    const uint32_t g2Rows = static_cast<uint32_t>(g2Stor.GetDim(0));

    const int64_t idsElems = idsStor.GetShapeSize();
    if (idsStor.GetDimNum() == 0U || idsElems < 0 || (idsElems % 8) != 0 ||
        (idsStor.GetDimNum() == 2U && idsStor.GetDim(1) != 8)) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid raw_row_ids shape: expected [T*8] or [T, 8]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t t64 = idsElems / 8;
    if (t64 < 0 || t64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 8U)) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid numTokens=%lld\n", static_cast<long long>(t64));
        return ge::GRAPH_FAILED;
    }
    const uint32_t T = static_cast<uint32_t>(t64);

    if (probsStor.GetShapeSize() != idsElems ||
        (probsStor.GetDimNum() == 2U && (probsStor.GetDim(0) != t64 || probsStor.GetDim(1) != 8))) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid probs shape: expected [T, 8]\n");
        return ge::GRAPH_FAILED;
    }

    const bool hasSharedIn = (context->GetOptionalInputDesc(3) != nullptr);
    const bool hasHiddenIn = (context->GetOptionalInputDesc(4) != nullptr);
    const bool hasGateWIn = (context->GetOptionalInputDesc(5) != nullptr);
    if ((!hasSharedIn && (hasHiddenIn || hasGateWIn)) || (hasHiddenIn != hasGateWIn)) {
        std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid optional input combo: shared=%d hidden=%d gate_w=%d "
                             "(valid: none, shared_out only, or shared_out+hidden+gate_w)\n",
                     hasSharedIn ? 1 : 0, hasHiddenIn ? 1 : 0, hasGateWIn ? 1 : 0);
        return ge::GRAPH_FAILED;
    }

    const uint32_t hasShared = hasSharedIn ? 1U : 0U;
    const uint32_t hasSharedGate = (hasSharedIn && hasHiddenIn && hasGateWIn) ? 1U : 0U;
    const int64_t expectTH = t64 * 2048LL;

    if (hasShared != 0U) {
        const auto* shShape = context->GetOptionalInputShape(3);
        if (shShape == nullptr ||
            shShape->GetStorageShape().GetDimNum() == 0U ||
            shShape->GetStorageShape().GetDim(shShape->GetStorageShape().GetDimNum() - 1U) != 2048 ||
            shShape->GetStorageShape().GetShapeSize() != expectTH) {
            std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid shared_out shape: expected [T, 2048]\n");
            return ge::GRAPH_FAILED;
        }
    }
    if (hasSharedGate != 0U) {
        const auto* hidShape = context->GetOptionalInputShape(4);
        const auto* gwShape = context->GetOptionalInputShape(5);
        if (hidShape == nullptr ||
            hidShape->GetStorageShape().GetDimNum() == 0U ||
            hidShape->GetStorageShape().GetDim(hidShape->GetStorageShape().GetDimNum() - 1U) != 2048 ||
            hidShape->GetStorageShape().GetShapeSize() != expectTH) {
            std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid hidden shape: expected [T, 2048]\n");
            return ge::GRAPH_FAILED;
        }
        if (gwShape == nullptr ||
            gwShape->GetStorageShape().GetDimNum() == 0U ||
            gwShape->GetStorageShape().GetDim(gwShape->GetStorageShape().GetDimNum() - 1U) != 2048 ||
            gwShape->GetStorageShape().GetShapeSize() != 2048) {
            std::fprintf(stderr, "[XllmMoeCombineSharedGate] invalid gate_w shape: expected [1, 2048] or [2048]\n");
            return ge::GRAPH_FAILED;
        }
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0U) maxAiv = 40U;
    uint32_t chunksH = (T * 8U <= maxAiv) ? 8U : ((T * 4U <= maxAiv) ? 4U : ((T * 2U <= maxAiv) ? 2U : 1U));
    uint32_t totalTasks = T * chunksH;
    uint32_t blk = (totalTasks == 0U) ? 1U : ((totalTasks < maxAiv) ? totalTasks : maxAiv);

    auto* td = context->GetTilingData<XllmMoeCombineSharedGateTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->hasShared = hasShared;
    td->hasSharedGate = hasSharedGate;
    td->chunksH = chunksH;
    td->blockDim = blk;
    td->g2Rows = g2Rows;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmMoeCombineSharedGate).Tiling(XllmMoeCombineSharedGateTilingFunc);
} // namespace optiling
