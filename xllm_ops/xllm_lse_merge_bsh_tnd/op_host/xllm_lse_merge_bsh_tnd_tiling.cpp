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
#include <cstdio>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmLseMergeBshTndTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* o1Shape = context->GetInputShape(0);
    const auto* l1Shape = context->GetInputShape(1);
    const auto* o2Shape = context->GetInputShape(2);
    const auto* l2Shape = context->GetInputShape(3);
    if (o1Shape == nullptr || l1Shape == nullptr || o2Shape == nullptr || l2Shape == nullptr) {
        std::fprintf(stderr, "XllmLseMergeBshTnd: missing required input shape\n");
        return ge::GRAPH_FAILED;
    }
    const auto& o1s = o1Shape->GetStorageShape();
    const auto& o2s = o2Shape->GetStorageShape();
    const auto& l1s = l1Shape->GetStorageShape();
    const auto& l2s = l2Shape->GetStorageShape();
    auto isValidOutTensor = [](const gert::Shape& s, int64_t expectedT) -> bool {
        const size_t nd = s.GetDimNum();
        if (nd == 3U) {
            return s.GetDim(0) == expectedT && s.GetDim(1) == 8 && s.GetDim(2) == 256;
        }
        if (nd == 2U) {
            return s.GetDim(0) == expectedT && s.GetDim(1) == 2048;
        }
        return false;
    };
    if (o1s.GetDimNum() < 2U || o1s.GetDim(0) < 0 ||
        o1s.GetDim(0) > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        std::fprintf(stderr, "XllmLseMergeBshTnd: invalid o1 shape\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t tSigned = o1s.GetDim(0);
    const bool validL1 =
        (l1s.GetDimNum() == 2U && l1s.GetDim(0) == 8 && l1s.GetDim(1) == tSigned) ||
        (l1s.GetDimNum() == 3U && l1s.GetDim(0) == 8 && l1s.GetDim(1) == tSigned && l1s.GetDim(2) == 1) ||
        (l1s.GetDimNum() == 4U && l1s.GetDim(0) == 1 && l1s.GetDim(1) == 8 && l1s.GetDim(2) == tSigned && l1s.GetDim(3) == 1);
    const bool validL2 =
        (l2s.GetDimNum() == 2U && l2s.GetDim(0) == tSigned && l2s.GetDim(1) == 8) ||
        (l2s.GetDimNum() == 3U && l2s.GetDim(0) == tSigned && l2s.GetDim(1) == 8 && l2s.GetDim(2) == 1);
    if (!isValidOutTensor(o1s, tSigned) || !isValidOutTensor(o2s, tSigned) || !validL1 || !validL2) {
        std::fprintf(stderr, "XllmLseMergeBshTnd: expect o1/o2 [T,8,256] (or [T,2048]), lse1 [8,T]/[1,8,T,1], lse2 [T,8]/[T,8,1]\n");
        return ge::GRAPH_FAILED;
    }
    const uint32_t hasGate = (context->GetOptionalInputDesc(4) != nullptr) ? 1U : 0U;
    if (hasGate != 0U) {
        const auto* gShape = context->GetOptionalInputShape(4);
        if (gShape == nullptr || !isValidOutTensor(gShape->GetStorageShape(), tSigned)) {
            std::fprintf(stderr, "XllmLseMergeBshTnd: gate must match [T,8,256] (or [T,2048])\n");
            return ge::GRAPH_FAILED;
        }
    }
    const uint32_t T = static_cast<uint32_t>(tSigned);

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
