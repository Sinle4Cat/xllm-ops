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
static ge::graphStatus XllmMoeGatingTopk8InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    auto* outWShape = context->GetOutputShape(0);
    auto* outIdxShape = context->GetOutputShape(1);
    if (xShape == nullptr || outWShape == nullptr || outIdxShape == nullptr) return ge::GRAPH_FAILED;
    if (xShape->GetDimNum() == 1U && xShape->GetDim(0) == -2) {
        *outWShape = gert::Shape({-1, 8});
        *outIdxShape = gert::Shape({-1, 8});
        return ge::GRAPH_SUCCESS;
    }
    if (xShape->GetDimNum() != 2U) return ge::GRAPH_FAILED;
    if (xShape->GetDim(1) >= 0 && xShape->GetDim(1) != 256) return ge::GRAPH_FAILED;
    int64_t T = xShape->GetDim(0);
    *outWShape = gert::Shape({T, 8});
    *outIdxShape = gert::Shape({T, 8});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmMoeGatingTopk8InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmMoeGatingTopk8).InferShape(XllmMoeGatingTopk8InferShape).InferDataType(XllmMoeGatingTopk8InferDataType);
} // namespace ge
