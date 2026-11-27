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

#include "../op_kernel/xllm_fused_moe_decode_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
inline uint64_t AlignUp512(uint64_t v) {
    return (v + 511ULL) & ~511ULL;
}
} // namespace

namespace optiling {
static ge::graphStatus XllmFusedMoeDecodeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* hShape = context->GetInputShape(0);
    const auto* w13Shape = context->GetInputShape(3);
    if (hShape == nullptr || w13Shape == nullptr) return ge::GRAPH_FAILED;
    const auto& hs = hShape->GetStorageShape();
    uint32_t T = static_cast<uint32_t>(hs.GetDim(0));
    if (T == 0U || T > 64U) return ge::GRAPH_FAILED;

    int64_t epStart = 0;
    int64_t epEnd = 256;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* p0 = attrs->GetInt(0);
        const int64_t* p1 = attrs->GetInt(1);
        if (p0 != nullptr) epStart = *p0;
        if (p1 != nullptr) epEnd = *p1;
    }
    if (epStart < 0) epStart = 0;
    if (epEnd <= epStart) epEnd = epStart + 256;

    const auto& w13Orig = w13Shape->GetOriginShape();
    const int64_t w13E = w13Orig.GetDim(0);
    const bool isEp2 = (w13E == 128) || ((epEnd - epStart) == 128);
    const uint64_t w13N = isEp2 ? 1024ULL : 512ULL;
    const uint64_t inter = isEp2 ? 512ULL : 256ULL;

    uint32_t hasShared = (context->GetOptionalInputDesc(5) != nullptr) ? 1U : 0U;
    uint32_t hasSharedGate =
        (hasShared != 0U && context->GetOptionalInputDesc(6) != nullptr) ? 1U : 0U;

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numAic = plat.GetCoreNumAic();
    if (numAic == 0U) numAic = 20U;
    if (numAic > 32U) numAic = 32U;
    uint32_t nAiv = numAic * 2U;

    uint32_t chunksH = 1U;
    if (T * 8U <= nAiv)      chunksH = 8U;
    else if (T * 4U <= nAiv) chunksH = 4U;
    else if (T * 2U <= nAiv) chunksH = 2U;
    else                     chunksH = 1U;

    uint64_t M = static_cast<uint64_t>(T) * 8ULL;
    uint64_t off = 0ULL;
    uint64_t offWsG1 = off;
    off += AlignUp512(M * w13N * sizeof(float));
    uint64_t offWsAct = off;
    off += AlignUp512(M * inter * 2ULL);
    uint64_t offWsG2 = off;
    off += AlignUp512(M * 2048ULL * sizeof(float));

    auto* td = context->GetTilingData<XllmFusedMoeDecodeTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->numAic = numAic;
    td->hasShared = hasShared;
    td->hasSharedGate = hasSharedGate;
    td->chunksH = chunksH;
    td->epStart = static_cast<uint32_t>(epStart);
    td->epEnd = static_cast<uint32_t>(epEnd);
    td->reserved0 = 0U;
    td->offWsG1 = offWsG1;
    td->offWsAct = offWsAct;
    td->offWsG2 = offWsG2;

    size_t sysWs = static_cast<size_t>(plat.GetLibApiWorkSpaceSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = static_cast<size_t>(off) + sysWs;

    const auto* w13Desc = context->GetInputDesc(3);
    const bool isNdWeight =
        (w13Desc != nullptr && w13Desc->GetStorageFormat() == ge::FORMAT_ND);
    context->SetTilingKey(isEp2 ? (isNdWeight ? 3ULL : 2ULL) : 1ULL);
    context->SetBlockDim(numAic);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmFusedMoeDecode).Tiling(XllmFusedMoeDecodeTilingFunc);
} // namespace optiling
