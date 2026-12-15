/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include <sstream>
#include <string>

#include "log/ops_log.h"
#include "register/op_def_registry.h"

namespace {
constexpr size_t kZIndex = 3;
constexpr size_t kConvStateIndex = 5;
constexpr size_t kSsmCacheIndex = 12;
constexpr size_t kNormOutputIndex = 0;
constexpr size_t kConvStateOutputIndex = 1;
constexpr size_t kSsmCacheOutputIndex = 2;

std::string FormatShape(const gert::Shape& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << shape.GetDim(i);
    }
    oss << "]";
    return oss.str();
}
}  // namespace

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] context is nullptr");
        return GRAPH_FAILED;
    }
    const gert::Shape *z_shape = context->GetInputShape(kZIndex);
    if (z_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] input 'z' (index 3) shape is nullptr");
        return GRAPH_FAILED;
    }
    if (z_shape->GetDimNum() != 3) {
        OPS_LOG_E(context,
                  "[MegaGdnPrefillOp][InferShape] input 'z' rank must be 3 ([tokens, num_heads, 128]), got %zu with shape %s",
                  z_shape->GetDimNum(), FormatShape(*z_shape).c_str());
        return GRAPH_FAILED;
    }
    const gert::Shape *conv_state_shape =
        context->GetInputShape(kConvStateIndex);
    if (conv_state_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] input 'conv_state' (index 5) shape is nullptr");
        return GRAPH_FAILED;
    }
    const gert::Shape *ssm_cache_shape = context->GetInputShape(kSsmCacheIndex);
    if (ssm_cache_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] input 'ssm_cache' (index 12) shape is nullptr");
        return GRAPH_FAILED;
    }
    gert::Shape *norm_out_shape = context->GetOutputShape(kNormOutputIndex);
    if (norm_out_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] output 'norm_output' (index 0) shape is nullptr");
        return GRAPH_FAILED;
    }
    gert::Shape *conv_out_shape = context->GetOutputShape(kConvStateOutputIndex);
    if (conv_out_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] output 'conv_state_out' (index 1) shape is nullptr");
        return GRAPH_FAILED;
    }
    gert::Shape *ssm_out_shape = context->GetOutputShape(kSsmCacheOutputIndex);
    if (ssm_out_shape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferShape] output 'ssm_cache_out' (index 2) shape is nullptr");
        return GRAPH_FAILED;
    }
    *norm_out_shape = *z_shape;
    *conv_out_shape = *conv_state_shape;
    *ssm_out_shape = *ssm_cache_shape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        OPS_LOG_E(context, "[MegaGdnPrefillOp][InferDataType] context is nullptr");
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(kNormOutputIndex, context->GetInputDataType(kZIndex));
    context->SetOutputDataType(kConvStateOutputIndex, context->GetInputDataType(kConvStateIndex));
    context->SetOutputDataType(kSsmCacheOutputIndex, context->GetInputDataType(kSsmCacheIndex));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaGdnPrefillOp)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
