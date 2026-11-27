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

#include "../op_kernel/xllm_moe_swiglu_gating_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmMoeSwigluGatingTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    if (xShape == nullptr) return ge::GRAPH_FAILED;
    uint32_t T = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(0));

    uint32_t epStart = 0U;
    uint32_t epEnd = 256U;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pStart = attrs->GetAttrPointer<int64_t>(0);
        const int64_t* pEnd = attrs->GetAttrPointer<int64_t>(1);
        if (pStart != nullptr && *pStart >= 0) epStart = static_cast<uint32_t>(*pStart);
        if (pEnd != nullptr && *pEnd >= 0) epEnd = static_cast<uint32_t>(*pEnd);
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0) maxAiv = 40U;
    uint32_t blk = (T == 0U) ? 1U : ((T < maxAiv) ? T : maxAiv);

    auto* td = context->GetTilingData<XllmMoeSwigluGatingTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->blockDim = blk;
    td->epStart = epStart;
    td->epEnd = epEnd;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmMoeSwigluGating).Tiling(XllmMoeSwigluGatingTilingFunc);
} // namespace optiling
