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

namespace optiling {
static ge::graphStatus XllmMoeCombineSharedGateTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* idsShape = context->GetInputShape(1);
    if (idsShape == nullptr) return ge::GRAPH_FAILED;
    uint32_t T = static_cast<uint32_t>(idsShape->GetStorageShape().GetShapeSize() / 8);

    uint32_t hasShared = (context->GetOptionalInputDesc(3) != nullptr) ? 1U : 0U;
    uint32_t hasSharedGate =
        (hasShared != 0U &&
         context->GetOptionalInputDesc(4) != nullptr &&
         context->GetOptionalInputDesc(5) != nullptr) ? 1U : 0U;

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

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmMoeCombineSharedGate).Tiling(XllmMoeCombineSharedGateTilingFunc);
} // namespace optiling
