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
static ge::graphStatus XllmFusedMoeDecodeInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* hShape = context->GetInputShape(0);
    auto* outShape = context->GetOutputShape(0);
    if (hShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (hShape->GetDimNum() == 1U && hShape->GetDim(0) == -2) {
        *outShape = *hShape;
        return ge::GRAPH_SUCCESS;
    }
    if (hShape->GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dim1 = hShape->GetDim(1);
    if (dim1 >= 0 && dim1 != 2048) return ge::GRAPH_FAILED;
    *outShape = *hShape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmFusedMoeDecodeInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmFusedMoeDecode).InferShape(XllmFusedMoeDecodeInferShape).InferDataType(XllmFusedMoeDecodeInferDataType);
} // namespace ge
