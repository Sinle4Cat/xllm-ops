/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "log/ops_log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnMtpDecode(
    gert::InferShapeContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  const gert::Shape* qkv_shape = context->GetInputShape(0);
  const gert::Shape* z_shape = context->GetInputShape(1);
  const gert::Shape* conv_state_shape = context->GetInputShape(5);
  const gert::Shape* ssm_state_shape = context->GetInputShape(8);
  if (qkv_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] input 'qkv' (index 0) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (z_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] input 'z' (index 1) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (conv_state_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] input 'convState' (index 5) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (ssm_state_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] input 'ssmState' (index 8) shape is nullptr");
    return ge::GRAPH_FAILED;
  }

  gert::Shape* conv_out_shape = context->GetOutputShape(0);
  if (conv_out_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] output 'convOut' (index 0) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  gert::Shape* conv_state_out_shape = context->GetOutputShape(1);
  if (conv_state_out_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] output 'convStateOut' (index 1) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  gert::Shape* ssm_state_out_shape = context->GetOutputShape(2);
  if (ssm_state_out_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] output 'ssmStateOut' (index 2) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  gert::Shape* out_shape = context->GetOutputShape(3);
  if (out_shape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferShape] output 'out' (index 3) shape is nullptr");
    return ge::GRAPH_FAILED;
  }

  *conv_out_shape = *qkv_shape;
  *conv_state_out_shape = *conv_state_shape;
  *ssm_state_out_shape = *ssm_state_shape;
  *out_shape = *z_shape;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnMtpDecode(gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][InferDataType] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, context->GetInputDataType(0));
  context->SetOutputDataType(1, context->GetInputDataType(5));
  context->SetOutputDataType(2, context->GetInputDataType(8));
  context->SetOutputDataType(3, context->GetInputDataType(1));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaGdnMtpDecode)
    .InferShape(InferShapeMegaGdnMtpDecode)
    .InferDataType(InferDataTypeMegaGdnMtpDecode);

}  // namespace ops
