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
static ge::graphStatus XllmSplitBaInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* inShape = context->GetInputShape(0);
    auto* out0 = context->GetOutputShape(0);
    auto* out1 = context->GetOutputShape(1);
    if (inShape == nullptr || out0 == nullptr || out1 == nullptr) return ge::GRAPH_FAILED;
    if (inShape->GetDimNum() == 1U && inShape->GetDim(0) == -2) {
        *out0 = gert::Shape({-1, 16});
        *out1 = gert::Shape({-1, 16});
        return ge::GRAPH_SUCCESS;
    }
    if (inShape->GetDimNum() != 2U) return ge::GRAPH_FAILED;
    if (inShape->GetDim(1) >= 0 && inShape->GetDim(1) != 32) return ge::GRAPH_FAILED;
    int64_t T = inShape->GetDim(0);
    *out0 = gert::Shape({T, 16});
    *out1 = gert::Shape({T, 16});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmSplitBaInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    auto dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    context->SetOutputDataType(1, dt);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmSplitBa).InferShape(XllmSplitBaInferShape).InferDataType(XllmSplitBaInferDataType);
} // namespace ge
