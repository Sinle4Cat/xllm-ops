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
static ge::graphStatus CascadeFlashDecodeInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* qShape = context->GetInputShape(0);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (qShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (qShape->GetDimNum() == 1U && qShape->GetDim(0) == -2) {
        *outShape = *qShape;
        return ge::GRAPH_SUCCESS;
    }
    if (qShape->GetDimNum() != 3U) {
        return ge::GRAPH_FAILED;
    }
    const int64_t d0 = qShape->GetDim(0);
    const int64_t d1 = qShape->GetDim(1);
    const int64_t d2 = qShape->GetDim(2);
    if ((d0 >= 0 && (d0 == 0 || d0 > 128)) ||
        (d1 >= 0 && d1 != 8) ||
        (d2 >= 0 && d2 != 256)) {
        return ge::GRAPH_FAILED;
    }
    *outShape = *qShape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus CascadeFlashDecodeInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CascadeFlashDecode).InferShape(CascadeFlashDecodeInferShape).InferDataType(CascadeFlashDecodeInferDataType);
} // namespace ge
