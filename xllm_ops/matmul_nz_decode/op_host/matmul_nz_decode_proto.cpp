/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "matmul_nz_decode_contract.h"
#include "register/op_def_registry.h"

namespace ge {
namespace {

graphStatus infer_shape(gert::InferShapeContext* context) {
  if (context == nullptr) {
    return GRAPH_FAILED;
  }
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  auto* y = context->GetOutputShape(0);
  if (x == nullptr || weight == nullptr || y == nullptr ||
      x->GetDimNum() != 2 || weight->GetDimNum() != 2 ||
      x->GetDim(0) != matmul_nz_decode::kM ||
      x->GetDim(1) != weight->GetDim(0) ||
      !matmul_nz_decode::supported_shape(x->GetDim(1), weight->GetDim(1))) {
    return GRAPH_FAILED;
  }
  y->SetDimNum(2);
  y->SetDim(0, matmul_nz_decode::kM);
  y->SetDim(1, weight->GetDim(1));
  return GRAPH_SUCCESS;
}

graphStatus infer_dtype(gert::InferDataTypeContext* context) {
  if (context == nullptr || context->GetInputDataType(0) != DT_BF16 ||
      context->GetInputDataType(1) != DT_BF16) {
    return GRAPH_FAILED;
  }
  context->SetOutputDataType(0, DT_BF16);
  return GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP(MatmulNzDecode).InferShape(infer_shape).InferDataType(infer_dtype);

}  // namespace ge
