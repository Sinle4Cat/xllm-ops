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
#include <cstdio>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus RejectArRms(const char* msg)
{
    std::fprintf(stderr, "XllmP2pAllreduceAddRmsNorm: %s\n", msg);
    return ge::GRAPH_FAILED;
}

bool CheckedProduct(const gert::Shape& s, int64_t& out)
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

static ge::graphStatus XllmP2pAllreduceAddRmsNormTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return RejectArRms("null tiling context");
    const auto* xShape = context->GetRequiredInputShape(0);
    const auto* resShape = context->GetRequiredInputShape(1);
    const auto* gamShape = context->GetRequiredInputShape(2);
    const auto* locIpcShape = context->GetRequiredInputShape(3);
    const auto* locGenShape = context->GetRequiredInputShape(5);
    if (xShape == nullptr || resShape == nullptr || gamShape == nullptr ||
        locIpcShape == nullptr || locGenShape == nullptr) {
        return RejectArRms("missing required input shape");
    }

    const auto* xDesc = context->GetRequiredInputDesc(0);
    const auto* resDesc = context->GetRequiredInputDesc(1);
    const auto* gamDesc = context->GetRequiredInputDesc(2);
    const auto* locIpcDesc = context->GetRequiredInputDesc(3);
    const auto* peerIpcDesc = context->GetOptionalInputDesc(4);
    const auto* locGenDesc = context->GetRequiredInputDesc(5);
    if (xDesc == nullptr || resDesc == nullptr || gamDesc == nullptr ||
        locIpcDesc == nullptr || locGenDesc == nullptr) {
        return RejectArRms("missing required input desc");
    }
    if (xDesc->GetDataType() != ge::DT_BF16 || resDesc->GetDataType() != ge::DT_BF16 ||
        gamDesc->GetDataType() != ge::DT_BF16 || locIpcDesc->GetDataType() != ge::DT_UINT8 ||
        locGenDesc->GetDataType() != ge::DT_INT64) {
        return RejectArRms("invalid input dtype (expect bf16 x/residual/gamma, uint8 ipc, int64 gen)");
    }

    const auto& xs = xShape->GetStorageShape();
    const auto& rs = resShape->GetStorageShape();
    const auto& gs = gamShape->GetStorageShape();
    int64_t xElems = 0, rElems = 0, gElems = 0;
    if (!CheckedProduct(xs, xElems) || !CheckedProduct(rs, rElems) || !CheckedProduct(gs, gElems)) {
        return RejectArRms("non-positive or overflowing input dimensions");
    }
    if (xs.GetDim(xs.GetDimNum() - 1) != xllm_p2p_ar_rms::kHiddenSize ||
        rs.GetDim(rs.GetDimNum() - 1) != xllm_p2p_ar_rms::kHiddenSize) {
        return RejectArRms("last dimension of x and residual must be 2048");
    }
    if (rElems != xElems) {
        return RejectArRms("residual element count must match x");
    }
    if (gElems != xllm_p2p_ar_rms::kHiddenSize) {
        return RejectArRms("gamma must contain exactly 2048 elements");
    }
    const int64_t tSigned = xElems / xllm_p2p_ar_rms::kHiddenSize;
    if (tSigned < 1 || tSigned > static_cast<int64_t>(xllm_p2p_ar_rms::kMaxTokens)) {
        return RejectArRms("numTokens T out of supported range [1, 128]");
    }
    const uint32_t T = static_cast<uint32_t>(tSigned);

    for (size_t outIdx = 0; outIdx < 2; ++outIdx) {
        const auto* outShape = context->GetOutputShape(outIdx);
        const auto* outDesc = context->GetOutputDesc(outIdx);
        if (outShape != nullptr) {
            int64_t outElems = 0;
            if (!CheckedProduct(outShape->GetStorageShape(), outElems) || outElems != xElems) {
                return RejectArRms("output shape mismatch with x");
            }
        }
        if (outDesc != nullptr && outDesc->GetDataType() != ge::DT_BF16) {
            return RejectArRms("output dtype must be BF16");
        }
    }

    float eps = 1e-6f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* pEps = attrs->GetAttrPointer<float>(0);
        if (pEps != nullptr) eps = *pEps;
    }

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxAiv = plat.GetCoreNumAiv();
    if (maxAiv == 0U) maxAiv = 40U;
    if (maxAiv > xllm_p2p_ar_rms::kMaxCores) maxAiv = xllm_p2p_ar_rms::kMaxCores;
    if (T > maxAiv * xllm_p2p_ar_rms::kMaxRowsPerCore * xllm_p2p_ar_rms::kMaxChunksPerCore) {
        return RejectArRms("T exceeds maxAiv * kMaxRowsPerCore * kMaxChunksPerCore capacity");
    }
    const uint32_t numCores = (T < maxAiv) ? T : maxAiv;

    int64_t locIpcBytes = 0, locGenElems = 0;
    if (!CheckedProduct(locIpcShape->GetStorageShape(), locIpcBytes) ||
        !CheckedProduct(locGenShape->GetStorageShape(), locGenElems)) {
        return RejectArRms("invalid local_ipc or local_gen shape");
    }
    if (static_cast<uint64_t>(locIpcBytes) < xllm_p2p_ar_rms::kBytesPerPeer) {
        return RejectArRms("local_ipc buffer smaller than 1-peer ring requirement (4227072 B)");
    }
    const uint64_t minGenElems =
        static_cast<uint64_t>(numCores - 1U) * xllm_p2p_ar_rms::kFlagStrideI64 +
        xllm_p2p_ar_rms::kFlagUnitI64;
    if (static_cast<uint64_t>(locGenElems) < minGenElems) {
        return RejectArRms("local_gen buffer too small for active core count");
    }

    const bool useShmem = (peerIpcDesc == nullptr);
    uint64_t maxPeers64 = static_cast<uint64_t>(locIpcBytes) / xllm_p2p_ar_rms::kBytesPerPeer;
    if (maxPeers64 > xllm_p2p_ar_rms::kMaxShmemPeers) {
        maxPeers64 = xllm_p2p_ar_rms::kMaxShmemPeers;
    }
    if (!useShmem) {
        if (peerIpcDesc->GetDataType() != ge::DT_UINT8) {
            return RejectArRms("peer_ipc dtype must be UINT8");
        }
        const auto* peerIpcShape = context->GetOptionalInputShape(4);
        int64_t peerIpcBytes = 0;
        if (peerIpcShape == nullptr ||
            !CheckedProduct(peerIpcShape->GetStorageShape(), peerIpcBytes) ||
            static_cast<uint64_t>(peerIpcBytes) < xllm_p2p_ar_rms::kBytesPerPeer) {
            return RejectArRms("peer_ipc buffer smaller than 1-peer ring requirement (4227072 B)");
        }
        maxPeers64 = 1ULL;
    }

    auto* td = context->GetTilingData<XllmP2pAllreduceAddRmsNormTilingData>();
    if (td == nullptr) return RejectArRms("null tiling data buffer");
    td->numTokens         = T;
    td->numCores          = numCores;
    td->maxSupportedPeers = static_cast<uint32_t>(maxPeers64);
    td->eps               = eps;

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return RejectArRms("null workspace pointer");
    ws[0] = 0;

    // TilingKey 1: Direct-IPC 2-rank (peer_ipc provided, zero GM state lookup)
    // TilingKey 2: Native CATCCOS::Arch::ShmemComm + ACLSHMEM multi-rank (peer_ipc == nullptr)
    context->SetTilingKey(useShmem ? 2ULL : 1ULL);
    context->SetBlockDim(numCores);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmP2pAllreduceAddRmsNorm).Tiling(XllmP2pAllreduceAddRmsNormTilingFunc);
} // namespace optiling
