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
    const auto* inShape = context->GetInputShape(0);
    if (inShape == nullptr) return ge::GRAPH_FAILED;
    int64_t T = inShape->GetDim(0);
    *context->GetOutputShape(0) = gert::Shape({T, 16});
    *context->GetOutputShape(1) = gert::Shape({T, 16});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmSplitBaInferDataType(gert::InferDataTypeContext* context)
{
    auto dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    context->SetOutputDataType(1, dt);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmSplitBa).InferShape(XllmSplitBaInferShape).InferDataType(XllmSplitBaInferDataType);
} // namespace ge
