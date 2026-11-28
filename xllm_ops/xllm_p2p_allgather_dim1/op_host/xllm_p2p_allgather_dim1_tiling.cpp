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
#include <cstdio>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus RejectAgDim1(const char* msg)
{
    std::fprintf(stderr, "XllmP2pAllgatherDim1: %s\n", msg);
    return ge::GRAPH_FAILED;
}

bool CheckedProductAg(const gert::Shape& s, int64_t& out)
{
    if (s.GetDimNum() == 0) return false;
    int64_t prod = 1;
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        int64_t d = s.GetDim(i);
        if (d <= 0 || prod > std::numeric_limits<int64_t>::max() / d) {
            return false;
        }
        prod *= d;
    }
    out = prod;
    return true;
}
} // namespace

static ge::graphStatus XllmP2pAllgatherDim1TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return RejectAgDim1("null tiling context");
    const auto* xShape = context->GetRequiredInputShape(0);
    const auto* locIpcShape = context->GetRequiredInputShape(1);
    const auto* locGenShape = context->GetRequiredInputShape(3);
    if (xShape == nullptr || locIpcShape == nullptr || locGenShape == nullptr) {
        return RejectAgDim1("missing required input shape");
    }

    const auto* xDesc = context->GetRequiredInputDesc(0);
    const auto* locIpcDesc = context->GetRequiredInputDesc(1);
    const auto* peerIpcDesc = context->GetOptionalInputDesc(2);
    const auto* locGenDesc = context->GetRequiredInputDesc(3);
    if (xDesc == nullptr || locIpcDesc == nullptr || locGenDesc == nullptr) {
        return RejectAgDim1("missing required input desc");
    }
    if (xDesc->GetDataType() != ge::DT_BF16 || locIpcDesc->GetDataType() != ge::DT_UINT8 ||
        locGenDesc->GetDataType() != ge::DT_INT64) {
        return RejectAgDim1("invalid input dtype (expect bf16 x, uint8 ipc, int64 gen)");
    }

    const auto& xs = xShape->GetStorageShape();
    if (xs.GetDimNum() != 2) return RejectAgDim1("x must be 2D [T, C]");
    const int64_t tSigned = xs.GetDim(0);
    const int64_t cSigned = xs.GetDim(1);
    if (tSigned <= 0 || cSigned <= 0 || (cSigned % 16) != 0) {
        return RejectAgDim1("T and C must be positive and C must be divisible by 16");
    }
    if (tSigned > static_cast<int64_t>(xllm_p2p_ag_dim1::kSlotElems) / cSigned) {
        return RejectAgDim1("T * C exceeds per-slot capacity (8,388,608 bf16)");
    }

    const bool useShmem = (peerIpcDesc == nullptr);

    int64_t rank = 0;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pRank = attrs->GetAttrPointer<int64_t>(0);
        if (pRank != nullptr) rank = *pRank;
    }
    uint32_t expectedWorldSize = 2U;
    if (!useShmem) {
        if (rank != 0 && rank != 1) {
            return RejectAgDim1("Direct-IPC Key1 requires rank in {0, 1}");
        }
        expectedWorldSize = 2U;
    } else {
        // ACLSHMEM Key2: device verifies actual PE count against expectedWorldSize.
        // rank in {0, 1} -> TP2 (worldSize=2); rank in [-8, -2] -> worldSize = -rank.
        if (rank == 0 || rank == 1) {
            expectedWorldSize = 2U;
        } else if (rank >= -xllm_p2p_ag_dim1::kMaxWorldSize &&
                   rank <= -xllm_p2p_ag_dim1::kMinWorldSize) {
            expectedWorldSize = static_cast<uint32_t>(-rank);
        } else {
            return RejectAgDim1("ACLSHMEM Key2 requires rank in {0, 1} or [-8, -2]");
        }
    }

    const auto* outShape = context->GetOutputShape(0);
    const auto* outDesc = context->GetOutputDesc(0);
    if (outShape != nullptr) {
        const auto& os = outShape->GetStorageShape();
        if (os.GetDimNum() != 2 || os.GetDim(0) != tSigned ||
            os.GetDim(1) != cSigned * static_cast<int64_t>(expectedWorldSize)) {
            return RejectAgDim1("out shape must be [T, expectedWorldSize * C]");
        }
    }
    if (outDesc != nullptr && outDesc->GetDataType() != ge::DT_BF16) {
        return RejectAgDim1("out dtype must be BF16");
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numCores = plat.GetCoreNumAiv();
    if (numCores == 0U) numCores = 40U;
    if (numCores > xllm_p2p_ag_dim1::kMaxFlagCores) numCores = xllm_p2p_ag_dim1::kMaxFlagCores;

    int64_t locIpcBytes = 0, locGenElems = 0;
    if (!CheckedProductAg(locIpcShape->GetStorageShape(), locIpcBytes) ||
        !CheckedProductAg(locGenShape->GetStorageShape(), locGenElems)) {
        return RejectAgDim1("invalid local_ipc or local_gen shape");
    }
    const uint64_t reqIpcBytes =
        static_cast<uint64_t>(expectedWorldSize - 1U) * xllm_p2p_ag_dim1::kBytesPerPeer;
    if (static_cast<uint64_t>(locIpcBytes) < reqIpcBytes) {
        return RejectAgDim1("local_ipc buffer smaller than (worldSize-1) * 33562624 B");
    }
    const uint64_t minGenElems =
        static_cast<uint64_t>(numCores - 1U) * xllm_p2p_ag_dim1::kFlagStrideI64 +
        xllm_p2p_ag_dim1::kFlagUnitI64;
    if (static_cast<uint64_t>(locGenElems) < minGenElems) {
        return RejectAgDim1("local_gen buffer too small for active core count");
    }
    if (!useShmem) {
        if (peerIpcDesc->GetDataType() != ge::DT_UINT8) {
            return RejectAgDim1("peer_ipc dtype must be UINT8");
        }
        const auto* peerIpcShape = context->GetOptionalInputShape(2);
        int64_t peerIpcBytes = 0;
        if (peerIpcShape == nullptr ||
            !CheckedProductAg(peerIpcShape->GetStorageShape(), peerIpcBytes) ||
            static_cast<uint64_t>(peerIpcBytes) < xllm_p2p_ag_dim1::kBytesPerPeer) {
            return RejectAgDim1("peer_ipc buffer smaller than 33562624 B");
        }
    }

    auto* td = context->GetTilingData<XllmP2pAllgatherDim1TilingData>();
    if (td == nullptr) return RejectAgDim1("null tiling data buffer");
    td->numRows           = static_cast<uint32_t>(tSigned);
    td->rowCols           = static_cast<uint32_t>(cSigned);
    td->rank              = (rank >= 0) ? static_cast<uint32_t>(rank) : 0U;
    td->numCores          = numCores;
    td->expectedWorldSize = expectedWorldSize;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return RejectAgDim1("null workspace pointer");
    ws[0] = 0;

    // TilingKey 1: Direct-IPC 2-rank; TilingKey 2: CATCCOS + ACLSHMEM multi-rank
    context->SetTilingKey(useShmem ? 2ULL : 1ULL);
    context->SetBlockDim(numCores);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmP2pAllgatherDim1).Tiling(XllmP2pAllgatherDim1TilingFunc);
} // namespace optiling
