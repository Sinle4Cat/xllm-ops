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
static ge::graphStatus XllmP2pAllreduceAddRmsNormInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* xShape = context->GetInputShape(0);
    auto* yOutShape = context->GetOutputShape(0);
    auto* rOutShape = context->GetOutputShape(1);
    if (xShape == nullptr || yOutShape == nullptr || rOutShape == nullptr) return ge::GRAPH_FAILED;
    if (xShape->GetDimNum() < 1U) return ge::GRAPH_FAILED;
    if (xShape->GetDimNum() == 1U && xShape->GetDim(0) == -2) {
        *yOutShape = *xShape;
        *rOutShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }
    const int64_t lastDim = xShape->GetDim(xShape->GetDimNum() - 1U);
    if (lastDim >= 0 && lastDim != 2048) return ge::GRAPH_FAILED;
    *yOutShape = *xShape;
    *rOutShape = *xShape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmP2pAllreduceAddRmsNormInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    auto dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    context->SetOutputDataType(1, dt);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmP2pAllreduceAddRmsNorm).InferShape(XllmP2pAllreduceAddRmsNormInferShape).InferDataType(XllmP2pAllreduceAddRmsNormInferDataType);
} // namespace ge
