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

#include "../op_kernel/xllm_p2p_allgather_dim1_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus XllmP2pAllgatherDim1TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    if (xShape == nullptr) return ge::GRAPH_FAILED;
    const auto& xs = xShape->GetStorageShape();
    if (xs.GetDimNum() != 2) return ge::GRAPH_FAILED;
    const uint64_t T = static_cast<uint64_t>(xs.GetDim(0));
    const uint64_t C = static_cast<uint64_t>(xs.GetDim(1));
    if (T == 0ULL || C == 0ULL || (C % 16ULL) != 0ULL) return ge::GRAPH_FAILED;
    if (T * C > 8388608ULL) return ge::GRAPH_FAILED;

    const bool useShmem = (context->GetOptionalInputDesc(2) == nullptr);

    int64_t rank = 0;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pRank = attrs->GetAttrPointer<int64_t>(0);
        if (pRank != nullptr) rank = *pRank;
    }
    if (!useShmem) {
        if (rank != 0 && rank != 1) return ge::GRAPH_FAILED;
    } else {
        // ACLSHMEM mode: device queries my_pe/n_pes from Catccos::Arch::ShmemComm;
        // accept rank in {0, 1} (TP2) or -worldSize in [-8, -2] (TP2..TP8).
        const bool validRank = (rank == 0 || rank == 1 || (rank <= -2 && rank >= -8));
        if (!validRank) return ge::GRAPH_FAILED;
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numCores = plat.GetCoreNumAiv();
    if (numCores == 0U) numCores = 40U;
    if (numCores > 128U) numCores = 128U; // matches kAgFlagBytes / 64B = 128 cores

    auto* td = context->GetTilingData<XllmP2pAllgatherDim1TilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->numRows  = static_cast<uint32_t>(T);
    td->rowCols  = static_cast<uint32_t>(C);
    td->rank     = (rank >= 0) ? static_cast<uint32_t>(rank) : 0U;
    td->numCores = numCores;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;

    // TilingKey 1: Direct-IPC 2-rank; TilingKey 2: CATCCOS + ACLSHMEM multi-rank
    context->SetTilingKey(useShmem ? 2ULL : 1ULL);
    context->SetBlockDim(numCores);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmP2pAllgatherDim1).Tiling(XllmP2pAllgatherDim1TilingFunc);
} // namespace optiling
