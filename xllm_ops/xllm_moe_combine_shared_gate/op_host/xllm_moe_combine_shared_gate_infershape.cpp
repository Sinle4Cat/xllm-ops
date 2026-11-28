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
#include <limits>

namespace ops {
static ge::graphStatus XllmMoeCombineSharedGateInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* idsShape = context->GetInputShape(1);
    auto* outShape = context->GetOutputShape(0);
    if (idsShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t ndim = idsShape->GetDimNum();
    if (ndim == 0U) {
        return ge::GRAPH_FAILED;
    }
    if (ndim == 1U && idsShape->GetDim(0) == -2) {
        *outShape = gert::Shape({-1, 2048});
        return ge::GRAPH_SUCCESS;
    }
    int64_t totalIds = 1;
    bool hasUnknown = false;
    for (size_t i = 0U; i < ndim; ++i) {
        const int64_t d = idsShape->GetDim(i);
        if (d < 0) {
            hasUnknown = true;
            break;
        }
        if (d == 0) {
            totalIds = 0;
            break;
        }
        if (totalIds > std::numeric_limits<int64_t>::max() / d) {
            return ge::GRAPH_FAILED;
        }
        totalIds *= d;
    }
    if (hasUnknown) {
        *outShape = gert::Shape({-1, 2048});
        return ge::GRAPH_SUCCESS;
    }
    if (totalIds < 0 || (totalIds % 8) != 0) {
        return ge::GRAPH_FAILED;
    }
    *outShape = gert::Shape({totalIds / 8, 2048});
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus XllmMoeCombineSharedGateInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(XllmMoeCombineSharedGate).InferShape(XllmMoeCombineSharedGateInferShape).InferDataType(XllmMoeCombineSharedGateInferDataType);
} // namespace ge
