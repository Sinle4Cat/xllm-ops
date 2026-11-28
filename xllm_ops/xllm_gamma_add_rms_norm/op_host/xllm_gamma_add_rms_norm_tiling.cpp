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

#include "../op_kernel/xllm_gamma_add_rms_norm_tiling.h"
#include <cstdio>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmGammaAddRmsNormTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    const auto* rShape = context->GetInputShape(1);
    const auto* gShape = context->GetInputShape(2);
    const auto* attrs = context->GetAttrs();
    if (xShape == nullptr || rShape == nullptr || gShape == nullptr || attrs == nullptr) {
        std::fprintf(stderr, "XllmGammaAddRmsNorm: missing input shape or attrs\n");
        return ge::GRAPH_FAILED;
    }

    const auto& xs = xShape->GetStorageShape();
    const auto& rs = rShape->GetStorageShape();
    const auto& gs = gShape->GetStorageShape();
    if (xs.GetDimNum() < 1 || rs.GetDimNum() < 1 ||
        xs.GetDim(xs.GetDimNum() - 1) != 2048 ||
        rs.GetDim(rs.GetDimNum() - 1) != 2048) {
        std::fprintf(stderr, "XllmGammaAddRmsNorm: last dim of x and residual must be 2048\n");
        return ge::GRAPH_FAILED;
    }
    int64_t totalEl = 1;
    for (size_t i = 0; i < xs.GetDimNum(); ++i) {
        int64_t d = xs.GetDim(i);
        if (d < 0) return ge::GRAPH_FAILED;
        if (d == 0) {
            totalEl = 0;
            break;
        }
        if (totalEl > std::numeric_limits<int64_t>::max() / d) {
            return ge::GRAPH_FAILED;
        }
        totalEl *= d;
    }
    if ((totalEl % 2048) != 0 || rs.GetShapeSize() != totalEl || gs.GetShapeSize() != 2048) {
        std::fprintf(stderr, "XllmGammaAddRmsNorm: invalid residual or gamma shape\n");
        return ge::GRAPH_FAILED;
    }
    int64_t tSigned = totalEl / 2048;
    if (tSigned < 0 || tSigned > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    uint32_t T = static_cast<uint32_t>(tSigned);
    const float* pEps = attrs->GetAttrPointer<float>(0);
    float eps = (pEps != nullptr) ? *pEps : 1e-6f;

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0) maxAiv = 40U;
    uint32_t blk = (T == 0U) ? 1U : ((T < maxAiv) ? T : maxAiv);

    auto* td = context->GetTilingData<XllmGammaAddRmsNormTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->blockDim = blk;
    td->eps = eps;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    context->SetBlockDim(blk);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmGammaAddRmsNorm).Tiling(XllmGammaAddRmsNormTilingFunc);
} // namespace optiling
