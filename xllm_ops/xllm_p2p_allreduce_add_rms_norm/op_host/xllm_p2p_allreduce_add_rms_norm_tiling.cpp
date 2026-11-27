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

#include "../op_kernel/xllm_p2p_allreduce_add_rms_norm_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmP2pAllreduceAddRmsNormTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    if (xShape == nullptr) return ge::GRAPH_FAILED;
    const auto& xs = xShape->GetStorageShape();
    uint64_t totalElems = 1ULL;
    for (size_t i = 0; i < xs.GetDimNum(); ++i) {
        totalElems *= static_cast<uint64_t>(xs.GetDim(i));
    }
    if (totalElems == 0ULL || (totalElems % 2048ULL) != 0ULL) return ge::GRAPH_FAILED;
    uint32_t T = static_cast<uint32_t>(totalElems / 2048ULL);
    if (T == 0U || T > 64U) return ge::GRAPH_FAILED;

    float eps = 1e-6f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* pEps = attrs->GetAttrPointer<float>(0);
        if (pEps != nullptr) eps = *pEps;
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0U) maxAiv = 40U;
    if (maxAiv > 64U) maxAiv = 64U; // matches kArRmsMaxCores = 64 in IPC ring
    // Kernel UB holds kMaxRowsPerCore = 2 rows/core -> require T <= maxAiv * 2
    if (T > maxAiv * 2U) return ge::GRAPH_FAILED;
    uint32_t numCores = (T < maxAiv) ? T : maxAiv;

    auto* td = context->GetTilingData<XllmP2pAllreduceAddRmsNormTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numTokens = T;
    td->numCores  = numCores;
    td->eps       = eps;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    // TilingKey 1: Direct-IPC 2-rank (peer_ipc provided, zero GM state lookup)
    // TilingKey 2: Native CATCCOS::Arch::ShmemComm + ACLSHMEM multi-rank (peer_ipc == nullptr)
    const bool useShmem = (context->GetOptionalInputDesc(4) == nullptr);
    context->SetTilingKey(useShmem ? 2ULL : 1ULL);
    context->SetBlockDim(numCores);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmP2pAllreduceAddRmsNorm).Tiling(XllmP2pAllreduceAddRmsNormTilingFunc);
} // namespace optiling
