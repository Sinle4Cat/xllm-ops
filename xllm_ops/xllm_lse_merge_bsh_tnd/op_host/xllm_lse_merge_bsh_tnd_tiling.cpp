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

#include "../op_kernel/xllm_lse_merge_bsh_tnd_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmLseMergeBshTndTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* o1Shape = context->GetInputShape(0);
    if (o1Shape == nullptr) return ge::GRAPH_FAILED;
    uint32_t T = static_cast<uint32_t>(o1Shape->GetStorageShape().GetDim(0));
    uint32_t hasGate = (context->GetOptionalInputDesc(4) != nullptr) ? 1U : 0U;

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0) maxAiv = 40U;
    uint32_t blk = (T == 0U) ? 1U : ((T < maxAiv) ? T : maxAiv);

    auto* td = context->GetTilingData<XllmLseMergeBshTndTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->blockDim = blk;
    td->hasGate = hasGate;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmLseMergeBshTnd).Tiling(XllmLseMergeBshTndTilingFunc);
} // namespace optiling
