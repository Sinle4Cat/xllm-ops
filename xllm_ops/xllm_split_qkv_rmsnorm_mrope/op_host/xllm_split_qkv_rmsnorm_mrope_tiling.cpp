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
#include <cstdio>
#include <limits>

namespace optiling {
static ge::graphStatus XllmSplitQkvRmsnormMropeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* inShape = context->GetInputShape(0);
    const auto* qwShape = context->GetInputShape(1);
    const auto* kwShape = context->GetInputShape(2);
    const auto* csShape = context->GetInputShape(3);
    const auto* patShape = context->GetInputShape(4);
    const auto* attrs = context->GetAttrs();
    if (inShape == nullptr || qwShape == nullptr || kwShape == nullptr ||
        csShape == nullptr || patShape == nullptr || attrs == nullptr) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] missing required input shape or attrs\n");
        return ge::GRAPH_FAILED;
    }

    const float* pEps = attrs->GetAttrPointer<float>(0);
    const int64_t* pNq = attrs->GetAttrPointer<int64_t>(1);
    const int64_t* pNkv = attrs->GetAttrPointer<int64_t>(2);
    const float eps = (pEps != nullptr) ? *pEps : 1e-6f;
    const int64_t nq64 = (pNq != nullptr) ? *pNq : 8;
    const int64_t nkv64 = (pNkv != nullptr) ? *pNkv : 1;
    if (nq64 < 1 || nq64 > 16 || nkv64 < 1 || nkv64 > 4) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] invalid head counts: nq=%lld (1..16), nkv=%lld (1..4)\n",
                     static_cast<long long>(nq64), static_cast<long long>(nkv64));
        return ge::GRAPH_FAILED;
    }
    const uint32_t nq = static_cast<uint32_t>(nq64);
    const uint32_t nkv = static_cast<uint32_t>(nkv64);
    const int64_t expectedCols = (2 * nq64 + 2 * nkv64) * 256;

    const auto& inStor = inShape->GetStorageShape();
    if (inStor.GetDimNum() != 2U || inStor.GetDim(0) < 0 ||
        inStor.GetDim(0) > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        inStor.GetDim(1) != expectedCols) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] invalid qkvg shape: expected [T>=0, %lld]\n",
                     static_cast<long long>(expectedCols));
        return ge::GRAPH_FAILED;
    }
    const int64_t t64 = inStor.GetDim(0);
    const uint32_t T = static_cast<uint32_t>(t64);

    if (qwShape->GetStorageShape().GetShapeSize() != 256 ||
        kwShape->GetStorageShape().GetShapeSize() != 256) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] invalid q_weight/k_weight size: expected 256\n");
        return ge::GRAPH_FAILED;
    }
    const auto& csStor = csShape->GetStorageShape();
    if (csStor.GetDimNum() == 0U ||
        csStor.GetDim(csStor.GetDimNum() - 1U) != 192 ||
        csStor.GetShapeSize() != t64 * 192LL) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] invalid cos_sin shape: expected [T, 192]\n");
        return ge::GRAPH_FAILED;
    }
    if (patShape->GetStorageShape().GetShapeSize() < 64) {
        std::fprintf(stderr, "[XllmSplitQkvRmsnormMrope] invalid gather_pattern size: expected >= 64\n");
        return ge::GRAPH_FAILED;
    }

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
