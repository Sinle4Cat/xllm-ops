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
static ge::graphStatus XllmMoeCombineSharedGateInferShape(gert::InferShapeContext* context)
{
    const auto* idsShape = context->GetInputShape(1);
    if (idsShape == nullptr) return ge::GRAPH_FAILED;
    int64_t T = idsShape->GetShapeSize() / 8;
    *context->GetOutputShape(0) = gert::Shape({T, 2048});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmMoeCombineSharedGateInferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmMoeCombineSharedGate).InferShape(XllmMoeCombineSharedGateInferShape).InferDataType(XllmMoeCombineSharedGateInferDataType);
} // namespace ge
