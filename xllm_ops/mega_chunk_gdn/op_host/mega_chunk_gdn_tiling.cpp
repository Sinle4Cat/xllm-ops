/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "mega_chunk_gdn_tiling.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "mega_chunk_gdn_tiling_a5.inc"

namespace {
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kChunkSize = 128;
constexpr uint32_t kHalfBytes = 2;
constexpr uint64_t kHWorkspacePadBytes = 512;
constexpr uint64_t kHWorkspaceAlignmentBytes = 16 * 1024 * 1024;
constexpr uint64_t kHWorkspaceMaxPhaseBytes = 8 * 1024 * 1024;

enum InputIndex {
    Q_INDEX = 0,
    K_INDEX,
    V_INDEX,
    G_INDEX,
    BETA_INDEX,
    MASK_LOWER_INDEX,
    MASK_FULL_INDEX,
    MINUS_IDENTITY_INDEX,
    CU_SEQLENS_INDEX,
    INITIAL_STATE_INDEX,
};

enum AttrIndex {
    NUM_MATRICES_ATTR = 0,
    HAS_INITIAL_STATE_ATTR,
    FFTS_ADDR_ATTR,
};

bool IsSupportedHeadPair(int64_t valueHeads, int64_t keyHeads)
{
    constexpr int64_t kMaxHeads = 64;
    return keyHeads > 0 && valueHeads >= 1 && valueHeads <= kMaxHeads && valueHeads % keyHeads == 0;
}

uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

uint64_t CalcUserWorkspaceBytes(uint32_t blockDim)
{
    const uint64_t tileBytes = static_cast<uint64_t>(kChunkSize) * kChunkSize * kHalfBytes;
    constexpr uint64_t kWorkspaceTileCount = 11;
    return static_cast<uint64_t>(blockDim) *
               (kWorkspaceTileCount * tileBytes +
                4 * kHWorkspacePadBytes) +
           kHWorkspaceAlignmentBytes + kHWorkspaceMaxPhaseBytes;
}

std::string ShapeToString(const gert::Shape &shape)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << shape.GetDim(i);
    }
    oss << "]";
    return oss.str();
}

ge::graphStatus FailTiling(const std::string &reason)
{
    std::cerr << "[MegaChunkGdnTiling] " << reason << std::endl;
    return ge::GRAPH_FAILED;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetSocVersion() ==
        platform_ascendc::SocVersion::ASCEND950) {
        return gdn_a5_backend::optiling::TilingFunc(context);
    }

    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool isAscend950 = platformInfo.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
    uint32_t blockDim = platformInfo.GetCoreNumAic();
    if (blockDim == 0) {
        blockDim = platformInfo.GetCoreNumAiv();
    }
    blockDim = std::max<uint32_t>(blockDim, 1);

    const gert::StorageShape *qShape = context->GetInputShape(Q_INDEX);
    const gert::StorageShape *kShape = context->GetInputShape(K_INDEX);
    const gert::StorageShape *vShape = context->GetInputShape(V_INDEX);
    const gert::StorageShape *gShape = context->GetInputShape(G_INDEX);
    const gert::StorageShape *betaShape = context->GetInputShape(BETA_INDEX);
    const gert::StorageShape *maskLowerShape = context->GetInputShape(MASK_LOWER_INDEX);
    const gert::StorageShape *maskFullShape = context->GetInputShape(MASK_FULL_INDEX);
    const gert::StorageShape *minusIdShape = context->GetInputShape(MINUS_IDENTITY_INDEX);
    const gert::StorageShape *cuShape = context->GetInputShape(CU_SEQLENS_INDEX);
    if (qShape == nullptr || kShape == nullptr || vShape == nullptr || gShape == nullptr || betaShape == nullptr ||
        maskLowerShape == nullptr || maskFullShape == nullptr || minusIdShape == nullptr || cuShape == nullptr) {
        return FailTiling("missing required input shape");
    }

    const auto &qOriginShape = qShape->GetOriginShape();
    const auto &kOriginShape = kShape->GetOriginShape();
    const auto &vOriginShape = vShape->GetOriginShape();
    const auto &gOriginShape = gShape->GetOriginShape();
    const auto &betaOriginShape = betaShape->GetOriginShape();
    const auto &cuOriginShape = cuShape->GetOriginShape();
    if (qOriginShape.GetDimNum() != 4 || kOriginShape.GetDimNum() != 4 || vOriginShape.GetDimNum() != 4 ||
        qOriginShape.GetDim(0) != 1 || kOriginShape.GetDim(0) != 1 || vOriginShape.GetDim(0) != 1 ||
        qOriginShape.GetDim(1) <= 0 || qOriginShape.GetDim(1) > std::numeric_limits<uint32_t>::max() ||
        qOriginShape.GetDim(2) <= 0 || qOriginShape.GetDim(2) > std::numeric_limits<uint32_t>::max() ||
        vOriginShape.GetDim(2) <= 0 || vOriginShape.GetDim(2) > std::numeric_limits<uint32_t>::max() ||
        kOriginShape.GetDim(1) != qOriginShape.GetDim(1) || vOriginShape.GetDim(1) != qOriginShape.GetDim(1) ||
        qOriginShape.GetDim(3) != kHeadDim || kOriginShape.GetDim(3) != kHeadDim ||
        vOriginShape.GetDim(3) != kHeadDim || kOriginShape.GetDim(2) != qOriginShape.GetDim(2) ||
        cuOriginShape.GetDimNum() != 1 || cuOriginShape.GetDim(0) < 2 ||
        (cuOriginShape.GetDim(0) - 1) > std::numeric_limits<uint32_t>::max()) {
        return FailTiling("invalid q/k/v/cu shape q=" + ShapeToString(qOriginShape) + " v=" +
                          ShapeToString(vOriginShape) + " cu=" + ShapeToString(cuOriginShape));
    }
    const uint32_t totalTokens = static_cast<uint32_t>(qOriginShape.GetDim(1));
    const uint32_t numKeyHeads = static_cast<uint32_t>(qOriginShape.GetDim(2));
    const uint32_t numHeads = static_cast<uint32_t>(vOriginShape.GetDim(2));
    if (!IsSupportedHeadPair(numHeads, numKeyHeads)) {
        return FailTiling("unsupported head pair H=" + std::to_string(numHeads) + " Hg=" +
                          std::to_string(numKeyHeads) + " q=" + ShapeToString(qOriginShape) + " v=" +
                          ShapeToString(vOriginShape));
    }
    const int64_t expectedGateElems = static_cast<int64_t>(totalTokens) * static_cast<int64_t>(numHeads);
    const int64_t minConstMatElems = static_cast<int64_t>(kChunkSize) * static_cast<int64_t>(kChunkSize);
#ifdef MEGA_CHUNK_GDN_BLOCKED_SOLVE
    const int64_t minMinusIdElems = 2 * minConstMatElems;
#else
    const int64_t minMinusIdElems = minConstMatElems;
#endif
    if (gOriginShape.GetShapeSize() != expectedGateElems || betaOriginShape.GetShapeSize() != expectedGateElems ||
        maskLowerShape->GetOriginShape().GetShapeSize() < minConstMatElems ||
        maskFullShape->GetOriginShape().GetShapeSize() < minConstMatElems ||
        minusIdShape->GetOriginShape().GetShapeSize() < minMinusIdElems) {
        return FailTiling("invalid g/beta/mask/minus_identity shape");
    }
    const int64_t batchSize = cuOriginShape.GetDim(0) - 1;

    int64_t numMatricesAttr = 0;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrPointer<int64_t>(NUM_MATRICES_ATTR) != nullptr) {
        numMatricesAttr = *attrs->GetAttrPointer<int64_t>(NUM_MATRICES_ATTR);
    }
    if (numMatricesAttr < 0 || numMatricesAttr > std::numeric_limits<uint32_t>::max()) {
        return FailTiling("invalid num_matrices attr=" + std::to_string(numMatricesAttr));
    }
    int64_t hasInitialState = 0;
    if (attrs != nullptr && attrs->GetAttrPointer<bool>(HAS_INITIAL_STATE_ATTR) != nullptr) {
        hasInitialState = *attrs->GetAttrPointer<bool>(HAS_INITIAL_STATE_ATTR) ? 1 : 0;
    }
    if (hasInitialState != 0) {
        const gert::StorageShape *initStateShape = context->GetInputShape(INITIAL_STATE_INDEX);
        const int64_t minStateElems =
            batchSize * static_cast<int64_t>(numHeads) * static_cast<int64_t>(kHeadDim) * static_cast<int64_t>(kHeadDim);
        if (initStateShape == nullptr || initStateShape->GetOriginShape().GetShapeSize() < minStateElems) {
            return FailTiling("invalid initial_state shape");
        }
    }
    uint64_t fftsAddr = 0;
    if (attrs != nullptr && attrs->GetAttrPointer<int64_t>(FFTS_ADDR_ATTR) != nullptr) {
        fftsAddr = static_cast<uint64_t>(*attrs->GetAttrPointer<int64_t>(FFTS_ADDR_ATTR));
    }

    uint32_t numMatrices = 0;
    if (numMatricesAttr > 0) {
        numMatrices = static_cast<uint32_t>(numMatricesAttr);
    } else {
        const uint64_t defaultMatrices =
            static_cast<uint64_t>(CeilDiv(totalTokens, kChunkSize)) * static_cast<uint64_t>(numHeads);
        if (defaultMatrices == 0 || defaultMatrices > std::numeric_limits<uint32_t>::max()) {
            return FailTiling("default num_matrices overflow");
        }
        numMatrices = static_cast<uint32_t>(defaultMatrices);
    }
    const uint64_t maxNonEmptySeqs =
        std::min<uint64_t>(static_cast<uint64_t>(batchSize), static_cast<uint64_t>(totalTokens));
    const uint64_t maxChunks =
        maxNonEmptySeqs + (static_cast<uint64_t>(totalTokens) - maxNonEmptySeqs) / static_cast<uint64_t>(kChunkSize);
    if ((numMatrices % numHeads) != 0 ||
        static_cast<uint64_t>(numMatrices) > maxChunks * static_cast<uint64_t>(numHeads) ||
        static_cast<uint64_t>(totalTokens) * static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(kChunkSize) >
            std::numeric_limits<uint32_t>::max()) {
        return FailTiling("num_matrices out of bounds num_matrices=" + std::to_string(numMatrices) +
                          " max_chunks=" + std::to_string(maxChunks) + " H=" + std::to_string(numHeads));
    }
    if (isAscend950) {
        // Keep every chunk/sequence of a head on the same MIX block.  The A5
        // Cube/UB tiled stages use local intra-block events and per-block
        // workspaces, so stable head ownership avoids a software all-core
        // barrier between fused stages.  Since work indices advance in
        // multiples of numHeads, any divisor of numHeads preserves ownership.
        const uint32_t maxBlocks =
            std::min<uint32_t>(blockDim, std::max<uint32_t>(numMatrices, 1));
        blockDim = std::min<uint32_t>(std::max<uint32_t>(numHeads, 1), maxBlocks);
        while (blockDim > 1 && (numHeads % blockDim) != 0) {
            --blockDim;
        }
    }

    MegaChunkGdnTilingData tiling;
    tiling.set_block_dim(blockDim);
    tiling.set_num_matrices(numMatrices);
    tiling.set_num_heads(numHeads);
    tiling.set_num_key_heads(numKeyHeads);
    tiling.set_has_initial_state(hasInitialState);
    tiling.set_batch_size(batchSize);
    tiling.set_seq_len(totalTokens);
    tiling.set_total_tokens(totalTokens);
    tiling.set_ffts_addr(fftsAddr);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return FailTiling("workspace size pointer is null H=" + std::to_string(numHeads) + " Hg=" +
                          std::to_string(numKeyHeads) + " T=" + std::to_string(totalTokens) +
                          " num_matrices=" + std::to_string(numMatrices));
    }
    workspaceSizes[0] = CalcUserWorkspaceBytes(blockDim) + platformInfo.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

struct MegaChunkGdnCompileInfo {};

static ge::graphStatus TilingParseForMegaChunkGdn(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaChunkGdn)
    .Tiling(TilingFunc)
    .TilingParse<MegaChunkGdnCompileInfo>(TilingParseForMegaChunkGdn);
}  // namespace optiling
