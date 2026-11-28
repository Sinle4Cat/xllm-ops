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

#include "../op_kernel/xllm_split_qkvzba_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdio>
#include <limits>

namespace optiling {
static ge::graphStatus XllmSplitQkvzbaTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* inShape = context->GetInputShape(0);
    if (inShape == nullptr) return ge::GRAPH_FAILED;
    const auto& st = inShape->GetStorageShape();
    if (st.GetDimNum() != 2U || st.GetDim(0) < 0 ||
        st.GetDim(0) > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        st.GetDim(1) < 6176 ||
        st.GetDim(1) > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        std::fprintf(stderr, "[XllmSplitQkvzba] invalid input shape: expected [T>=0, strideCols>=6176]\n");
        return ge::GRAPH_FAILED;
    }
    uint32_t T = static_cast<uint32_t>(st.GetDim(0));
    uint32_t strideCols = static_cast<uint32_t>(st.GetDim(1));

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0) maxAiv = 40U;
    uint32_t blk = (T == 0U) ? 1U : ((T < maxAiv) ? T : maxAiv);

    auto* td = context->GetTilingData<XllmSplitQkvzbaTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->strideCols = strideCols;
    td->blockDim = blk;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmSplitQkvzba).Tiling(XllmSplitQkvzbaTilingFunc);
} // namespace optiling
