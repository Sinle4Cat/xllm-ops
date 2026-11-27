/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "register/op_def_registry.h"

namespace ge {
namespace {
bool HasShape(const gert::Shape* shape, int64_t rows, int64_t columns) {
  return shape != nullptr && shape->GetDimNum() == 2 &&
         shape->GetDim(0) == rows && shape->GetDim(1) == columns;
}

graphStatus InferShape(gert::InferShapeContext* context) {
  if (context == nullptr || !HasShape(context->GetInputShape(0), 16, 2048) ||
      !HasShape(context->GetInputShape(1), 2048, 512) ||
      !HasShape(context->GetInputShape(2), 2048, 1)) {
    return GRAPH_FAILED;
  }
  auto* gate_up_out = context->GetOutputShape(0);
  auto* scalar_out = context->GetOutputShape(1);
  if (gate_up_out == nullptr || scalar_out == nullptr) {
    return GRAPH_FAILED;
  }
  gate_up_out->SetDimNum(2);
  gate_up_out->SetDim(0, 16);
  gate_up_out->SetDim(1, 512);
  scalar_out->SetDimNum(2);
  scalar_out->SetDim(0, 16);
  scalar_out->SetDim(1, 1);
  return GRAPH_SUCCESS;
}

graphStatus InferDataType(gert::InferDataTypeContext* context) {
  if (context == nullptr) {
    return GRAPH_FAILED;
  }
  for (size_t i = 0; i < 3; ++i) {
    if (context->GetInputDataType(i) != DT_BF16) {
      return GRAPH_FAILED;
    }
  }
  context->SetOutputDataType(0, DT_BF16);
  context->SetOutputDataType(1, DT_BF16);
  return GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP(SharedExpertMatmulNz)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ge
