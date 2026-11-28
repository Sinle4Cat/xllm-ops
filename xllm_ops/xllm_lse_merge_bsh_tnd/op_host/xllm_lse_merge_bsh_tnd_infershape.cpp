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
static ge::graphStatus XllmLseMergeBshTndInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* o1Shape = context->GetInputShape(0);
    auto* outShape = context->GetOutputShape(0);
    if (o1Shape == nullptr || outShape == nullptr) return ge::GRAPH_FAILED;
    const size_t ndim = o1Shape->GetDimNum();
    if (ndim == 1U && o1Shape->GetDim(0) == -2) {
        *outShape = *o1Shape;
        return ge::GRAPH_SUCCESS;
    }
    if (ndim == 3U) {
        if ((o1Shape->GetDim(1) >= 0 && o1Shape->GetDim(1) != 8) ||
            (o1Shape->GetDim(2) >= 0 && o1Shape->GetDim(2) != 256)) {
            return ge::GRAPH_FAILED;
        }
    } else if (ndim == 2U) {
        if (o1Shape->GetDim(1) >= 0 && o1Shape->GetDim(1) != 2048) {
            return ge::GRAPH_FAILED;
        }
    } else {
        return ge::GRAPH_FAILED;
    }
    *outShape = *o1Shape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmLseMergeBshTndInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmLseMergeBshTnd).InferShape(XllmLseMergeBshTndInferShape).InferDataType(XllmLseMergeBshTndInferDataType);
} // namespace ge
