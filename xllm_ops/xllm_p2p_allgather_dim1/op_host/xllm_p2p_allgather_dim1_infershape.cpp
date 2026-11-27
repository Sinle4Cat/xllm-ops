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

#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus XllmP2pAllgatherDim1InferShape(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    if (xShape == nullptr || xShape->GetDimNum() != 2) return ge::GRAPH_FAILED;
    int64_t worldSize = 2;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pRank = attrs->GetAttrPointer<int64_t>(0);
        // Backward-compatible ABI:
        //   rank >= 0 -> 2-rank mode (worldSize = 2)
        //   rank <  0 -> ACLSHMEM multi-rank mode (worldSize = -rank in [2..8])
        if (pRank != nullptr && *pRank < 0) {
            worldSize = -(*pRank);
            if (worldSize < 2 || worldSize > 8) return ge::GRAPH_FAILED;
        }
    }

    auto* outShape = context->GetOutputShape(0);
    outShape->SetDimNum(2);
    outShape->SetDim(0, xShape->GetDim(0));
    outShape->SetDim(1, xShape->GetDim(1) * worldSize);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmP2pAllgatherDim1InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmP2pAllgatherDim1).InferShape(XllmP2pAllgatherDim1InferShape).InferDataType(XllmP2pAllgatherDim1InferDataType);
} // namespace ge
