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
#include <cstdio>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
inline uint64_t AlignUp512(uint64_t v) {
    return (v + 511ULL) & ~511ULL;
}
inline ge::graphStatus RejectFusedMoe(const char* msg) {
    std::fprintf(stderr, "XllmFusedMoeDecode: %s\n", msg);
    return ge::GRAPH_FAILED;
}
inline bool CheckFractalNzStorage(const gert::Shape& stor, int64_t E, int64_t D1, int64_t D2) {
    const size_t nd = stor.GetDimNum();
    if (nd == 3U) {
        // CANN ACLNN Nnopbase passes viewDims as GetStorageShape() while preserving FORMAT_FRACTAL_NZ.
        return stor.GetDim(0) == E && stor.GetDim(1) == D1 && stor.GetDim(2) == D2;
    }
    if (nd == 5U) {
        const bool bf16Nz = (stor.GetDim(0) == E && stor.GetDim(1) == D2 / 16 &&
                             stor.GetDim(2) == D1 / 16 && stor.GetDim(3) == 16 && stor.GetDim(4) == 16);
        const bool xllmNz = (stor.GetDim(0) == E && stor.GetDim(1) == D2 / 32 &&
                             stor.GetDim(2) == D1 / 16 && stor.GetDim(3) == 16 && stor.GetDim(4) == 32);
        return bf16Nz || xllmNz;
    }
    if (nd == 4U) {
        return stor.GetDim(0) == E && stor.GetDim(1) == D2 / 16 &&
               stor.GetDim(2) == D1 && stor.GetDim(3) == 16;
    }
    return false;
}
} // namespace

namespace optiling {
static ge::graphStatus XllmFusedMoeDecodeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return RejectFusedMoe("null tiling context");
    const auto* hShape = context->GetInputShape(0);
    const auto* idsShape = context->GetInputShape(1);
    const auto* wgtShape = context->GetInputShape(2);
    const auto* w13Shape = context->GetInputShape(3);
    const auto* w2Shape = context->GetInputShape(4);
    if (hShape == nullptr || idsShape == nullptr || wgtShape == nullptr ||
        w13Shape == nullptr || w2Shape == nullptr) {
        return RejectFusedMoe("missing required input shape");
    }

    const auto& hs = hShape->GetStorageShape();
    if (hs.GetDimNum() != 2 || hs.GetDim(0) < 1 || hs.GetDim(0) > 128 || hs.GetDim(1) != 2048) {
        return RejectFusedMoe("hidden_states must be [T, 2048] with 1 <= T <= 128");
    }
    const int64_t tSigned = hs.GetDim(0);
    const uint32_t T = static_cast<uint32_t>(tSigned);
    const int64_t mSigned = tSigned * 8;

    const auto& idsSt = idsShape->GetStorageShape();
    const auto& wgtSt = wgtShape->GetStorageShape();
    if (idsSt.GetShapeSize() != mSigned || wgtSt.GetShapeSize() != mSigned) {
        return RejectFusedMoe("topk_ids and topk_weights must have T*8 elements");
    }

    int64_t epStart = 0;
    int64_t epEnd = 256;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* p0 = attrs->GetInt(0);
        const int64_t* p1 = attrs->GetInt(1);
        if (p0 != nullptr) epStart = *p0;
        if (p1 != nullptr) epEnd = *p1;
    }
    if (epStart < 0 || epEnd <= epStart || epEnd > 256) {
        return RejectFusedMoe("ep_start/ep_end must satisfy 0 <= ep_start < ep_end <= 256");
    }

    const auto& w13Orig = w13Shape->GetOriginShape();
    const auto& w2Orig = w2Shape->GetOriginShape();
    if (w13Orig.GetDimNum() != 3 || w2Orig.GetDimNum() != 3) {
        return RejectFusedMoe("w13 and w2 must be 3D tensors");
    }
    const int64_t w13E = w13Orig.GetDim(0);
    const int64_t w2E = w2Orig.GetDim(0);
    if ((w13E != 128 && w13E != 256) || w2E != w13E) {
        return RejectFusedMoe("w13/w2 expert count must match and be 128 (EP2) or 256 (EP1)");
    }
    if ((epEnd - epStart) != w13E) {
        return RejectFusedMoe("ep_end - ep_start must match local expert count of w13/w2");
    }
    const bool isEp2 = (w13E == 128);
    const uint64_t w13N = isEp2 ? 1024ULL : 512ULL;
    const uint64_t inter = isEp2 ? 512ULL : 256ULL;

    const auto* w13Desc = context->GetInputDesc(3);
    const auto* w2Desc = context->GetInputDesc(4);
    if (w13Desc == nullptr || w2Desc == nullptr) {
        return RejectFusedMoe("missing w13/w2 tensor desc");
    }
    const auto w13Fmt = w13Desc->GetStorageFormat();
    const auto w2Fmt = w2Desc->GetStorageFormat();
    if (w13Fmt != w2Fmt) {
        return RejectFusedMoe("w13 and w2 storage formats must match");
    }
    const bool w13IsNd = (w13Fmt == ge::FORMAT_ND);
    const bool w13IsNz = (w13Fmt == ge::FORMAT_FRACTAL_NZ);
    if (!w13IsNd && !w13IsNz) {
        return RejectFusedMoe("w13 and w2 storage format must be ND or FRACTAL_NZ");
    }
    if (!isEp2 && w13IsNd) {
        return RejectFusedMoe("EP1 (256 experts) requires FRACTAL_NZ weights (ND unsupported on Key1)");
    }

    // Validate weight matrix dimensions for the selected layout and pick TilingKey:
    //   Key 1: EP1 FRACTAL_NZ_NN  (w13 [256,2048,512],  w2 [256,256,2048])
    //   Key 2: EP2 FRACTAL_NZ_NT  (w13 [128,1024,2048], w2 [128,2048,512])
    //   Key 3: EP2 ND_NT          (w13 [128,1024,2048], w2 [128,2048,512])
    //   Key 4: EP2 FRACTAL_NZ_NN  (w13 [128,2048,1024], w2 [128,512,2048])
    uint64_t tilingKey = 1ULL;
    if (!isEp2) {
        // EP1 NZ_NN (Key1): logical w13 [256, 2048, 512], w2 [256, 256, 2048], FORMAT_FRACTAL_NZ
        if (w13Orig.GetDim(1) != 2048 || w13Orig.GetDim(2) != 512 ||
            w2Orig.GetDim(1) != 256 || w2Orig.GetDim(2) != 2048) {
            return RejectFusedMoe("EP1 requires w13 [256,2048,512] and w2 [256,256,2048]");
        }
        if (!CheckFractalNzStorage(w13Shape->GetStorageShape(), 256, 2048, 512) ||
            !CheckFractalNzStorage(w2Shape->GetStorageShape(), 256, 256, 2048)) {
            return RejectFusedMoe("EP1 NZ_NN physical FRACTAL_NZ storage shape mismatch");
        }
        tilingKey = 1ULL;
    } else if (w13IsNd) {
        // EP2 ND_NT (Key3): w13 [128, 1024, 2048], w2 [128, 2048, 512], FORMAT_ND
        if (w13Orig.GetDim(1) != 1024 || w13Orig.GetDim(2) != 2048 ||
            w2Orig.GetDim(1) != 2048 || w2Orig.GetDim(2) != 512) {
            return RejectFusedMoe("EP2 ND_NT requires w13 [128,1024,2048] and w2 [128,2048,512]");
        }
        tilingKey = 3ULL;
    } else if (w13Orig.GetDim(1) == 2048 && w13Orig.GetDim(2) == 1024 &&
               w2Orig.GetDim(1) == 512 && w2Orig.GetDim(2) == 2048) {
        // EP2 NZ_NN (Key4): logical w13 [128, 2048, 1024], w2 [128, 512, 2048], FORMAT_FRACTAL_NZ
        if (!CheckFractalNzStorage(w13Shape->GetStorageShape(), 128, 2048, 1024) ||
            !CheckFractalNzStorage(w2Shape->GetStorageShape(), 128, 512, 2048)) {
            return RejectFusedMoe("EP2 NZ_NN physical FRACTAL_NZ storage shape mismatch");
        }
        tilingKey = 4ULL;
    } else if (w13Orig.GetDim(1) == 1024 && w13Orig.GetDim(2) == 2048 &&
               w2Orig.GetDim(1) == 2048 && w2Orig.GetDim(2) == 512) {
        // EP2 NZ_NT (Key2): logical w13 [128, 1024, 2048], w2 [128, 2048, 512], FORMAT_FRACTAL_NZ
        if (!CheckFractalNzStorage(w13Shape->GetStorageShape(), 128, 1024, 2048) ||
            !CheckFractalNzStorage(w2Shape->GetStorageShape(), 128, 2048, 512)) {
            return RejectFusedMoe("EP2 NZ_NT physical FRACTAL_NZ storage shape mismatch");
        }
        tilingKey = 2ULL;
    } else {
        return RejectFusedMoe(
            "EP2 FRACTAL_NZ requires NZ_NT ([128,1024,2048]/[128,2048,512]) "
            "or NZ_NN ([128,2048,1024]/[128,512,2048])");
    }

    const bool hasSharedOpt = (context->GetOptionalInputDesc(5) != nullptr);
    const bool hasSharedGateOpt = (context->GetOptionalInputDesc(6) != nullptr);
    if (!hasSharedOpt && hasSharedGateOpt) {
        return RejectFusedMoe("shared_gate_w provided without shared_out");
    }
    if (hasSharedOpt) {
        const auto* shShape = context->GetOptionalInputShape(5);
        if (shShape == nullptr || shShape->GetStorageShape().GetShapeSize() != tSigned * 2048) {
            return RejectFusedMoe("shared_out must contain T*2048 elements");
        }
    }
    if (hasSharedGateOpt) {
        const auto* gwShape = context->GetOptionalInputShape(6);
        if (gwShape == nullptr || gwShape->GetStorageShape().GetShapeSize() != 2048) {
            return RejectFusedMoe("shared_gate_w must contain 2048 elements");
        }
    }
    uint32_t hasShared = hasSharedOpt ? 1U : 0U;
    uint32_t hasSharedGate = hasSharedGateOpt ? 1U : 0U;

    const auto* outShape = context->GetOutputShape(0);
    if (outShape != nullptr && outShape->GetStorageShape().GetShapeSize() != tSigned * 2048) {
        return RejectFusedMoe("output shape must match hidden_states [T, 2048]");
    }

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
    if (td == nullptr) return RejectFusedMoe("null tiling data buffer");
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
    if (ws == nullptr) return RejectFusedMoe("null workspace pointer");
    ws[0] = static_cast<size_t>(off) + sysWs;

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(numAic);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(XllmFusedMoeDecode).Tiling(XllmFusedMoeDecodeTilingFunc);
} // namespace optiling
