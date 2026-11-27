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

#include "../op_kernel/xllm_split_qkv_rmsnorm_mrope_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmSplitQkvRmsnormMropeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* inShape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    if (inShape == nullptr || attrs == nullptr) return ge::GRAPH_FAILED;

    uint32_t T = static_cast<uint32_t>(inShape->GetStorageShape().GetDim(0));
    const float* pEps = attrs->GetAttrPointer<float>(0);
    const int64_t* pNq = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* pNkv = attrs->GetAttrPointer<int64_t>(2);
    float eps = (pEps != nullptr) ? *pEps : 1e-6f;
    uint32_t nq = (pNq != nullptr) ? static_cast<uint32_t>(*pNq) : 8U;
    uint32_t nkv = (pNkv != nullptr) ? static_cast<uint32_t>(*pNkv) : 1U;
    if (nq == 0 || nq > 16 || nkv == 0 || nkv > 4) return ge::GRAPH_FAILED;

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0) maxAiv = 40U;
    uint32_t blk = (T == 0U) ? 1U : ((T < maxAiv) ? T : maxAiv);

    auto* td = context->GetTilingData<XllmSplitQkvRmsnormMropeTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->numQHeads = nq;
    td->numKvHeads = nkv;
    td->blockDim = blk;
    td->eps = eps;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmSplitQkvRmsnormMrope).Tiling(XllmSplitQkvRmsnormMropeTilingFunc);
} // namespace optiling
