/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "aclnn_matmul_nz_decode.h"

#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "../matmul_nz_decode_contract.h"
#include "opdev/common_types.h"
#include "opdev/op_executor.h"

extern "C" aclnnStatus aclnnInnerMatmulNzDecodeGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* y,
    uint64_t* workspaceSize, aclOpExecutor** executor);
extern "C" aclnnStatus aclnnInnerMatmulNzDecode(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream);

namespace {

aclnnStatus reject(const char* message, aclnnStatus status) {
  std::fprintf(stderr, "aclnnMatmulNzDecode: %s\n", message);
  return status;
}

template <class Shape>
bool has_shape(const Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) {
    return false;
  }
  size_t axis = 0;
  for (const auto dim : dims) {
    if (shape.GetDim(axis++) != dim) {
      return false;
    }
  }
  return true;
}

bool valid_tensor(const aclTensor* tensor, op::Format format) {
  return tensor->GetData() != nullptr &&
         tensor->GetDataType() == op::DataType::DT_BF16 &&
         tensor->GetStorageFormat() == format &&
         tensor->GetPlacement() == gert::kOnDeviceHbm &&
         tensor->GetViewOffset() == 0 &&
         reinterpret_cast<uintptr_t>(tensor->GetData()) % 32 == 0;
}

bool row_major(const aclTensor* tensor, int64_t columns) {
  const auto& strides = tensor->GetViewStrides();
  return strides.size() == 2 && strides.data()[0] == columns &&
         strides.data()[1] == 1;
}

bool output_is_disjoint(const aclTensor* x, const aclTensor* weight,
                        const aclTensor* y, uint64_t k, uint64_t n) {
  const uintptr_t y_begin = reinterpret_cast<uintptr_t>(y->GetData());
  const uint64_t y_bytes = matmul_nz_decode::kM * n * sizeof(uint16_t);
  const uintptr_t x_begin = reinterpret_cast<uintptr_t>(x->GetData());
  const uint64_t x_bytes = matmul_nz_decode::kM * k * sizeof(uint16_t);
  const uintptr_t w_begin = reinterpret_cast<uintptr_t>(weight->GetData());
  const uint64_t w_bytes = ((n + 15) / 16) * k * 16 * sizeof(uint16_t);
  const uintptr_t max_address = std::numeric_limits<uintptr_t>::max();
  if (y_begin > max_address - y_bytes || x_begin > max_address - x_bytes ||
      w_begin > max_address - w_bytes) {
    return false;
  }
  return !(y_begin < x_begin + x_bytes && x_begin < y_begin + y_bytes) &&
         !(y_begin < w_begin + w_bytes && w_begin < y_begin + y_bytes);
}

}  // namespace

extern "C" aclnnStatus aclnnMatmulNzDecodeGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* y,
    uint64_t* workspaceSize, aclOpExecutor** executor) {
  if (x == nullptr || weight == nullptr || y == nullptr ||
      workspaceSize == nullptr || executor == nullptr) {
    return reject("输入、输出、workspaceSize 和 executor 均须非空",
                  ACLNN_ERR_PARAM_NULLPTR);
  }
  *workspaceSize = 0;
  *executor = nullptr;
  if (!valid_tensor(x, op::Format::FORMAT_ND) ||
      !valid_tensor(weight, op::Format::FORMAT_FRACTAL_NZ) ||
      !valid_tensor(y, op::Format::FORMAT_ND)) {
    return reject("须为 NPU BF16：x/y ND、weight NZ，零偏移且地址32字节对齐",
                  ACLNN_ERR_PARAM_INVALID);
  }
  const auto& x_shape = x->GetViewShape();
  const auto& weight_shape = weight->GetViewShape();
  if (x_shape.GetDimNum() != 2 || weight_shape.GetDimNum() != 2 ||
      x_shape.GetDim(0) != matmul_nz_decode::kM ||
      x_shape.GetDim(1) != weight_shape.GetDim(0)) {
    return reject("逻辑 shape 须为 x[16,K]、weight[K,N]",
                  ACLNN_ERR_PARAM_INVALID);
  }
  const int64_t k = x_shape.GetDim(1);
  const int64_t n = weight_shape.GetDim(1);
  if (!matmul_nz_decode::supported_shape(k, n)) {
    return reject("K/N 组合超出已登记的七种 shape", ACLNN_ERR_PARAM_INVALID);
  }
  if (!has_shape(y->GetViewShape(), {matmul_nz_decode::kM, n}) ||
      !row_major(x, k) || !row_major(weight, n) || !row_major(y, n) ||
      !has_shape(x->GetStorageShape(), {matmul_nz_decode::kM, k}) ||
      !has_shape(y->GetStorageShape(), {matmul_nz_decode::kM, n}) ||
      !has_shape(weight->GetStorageShape(), {(n + 15) / 16, k / 16, 16, 16})) {
    return reject("须为标准连续二维描述符，weight 的完整物理存储须为 NZ[N1,K1,K0,N0]",
                  ACLNN_ERR_PARAM_INVALID);
  }
  if (!output_is_disjoint(x, weight, y, static_cast<uint64_t>(k),
                          static_cast<uint64_t>(n))) {
    return reject("输出存储须与输入和权重分离", ACLNN_ERR_PARAM_INVALID);
  }
  return aclnnInnerMatmulNzDecodeGetWorkspaceSize(x, weight, y, workspaceSize,
                                                 executor);
}

extern "C" aclnnStatus aclnnMatmulNzDecode(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream) {
  return aclnnInnerMatmulNzDecode(workspace, workspaceSize, executor, stream);
}
