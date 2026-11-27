/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "aclnn_shared_expert_matmul_nz.h"

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_executor.h"

extern "C" {
aclnnStatus aclnnInnerSharedExpertMatmulNzGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gateUp,
    const aclTensor* scalar,
    const aclTensor* gateUpOut,
    const aclTensor* scalarOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnInnerSharedExpertMatmulNz(void* workspace,
                                           uint64_t workspaceSize,
                                           aclOpExecutor* executor,
                                           aclrtStream stream);
}

namespace {
bool HasShape(const op::Shape& shape,
              std::initializer_list<int64_t> dimensions) {
  if (shape.GetDimNum() != dimensions.size()) {
    return false;
  }
  size_t index = 0;
  for (const int64_t dimension : dimensions) {
    if (shape.GetDim(index++) != dimension) {
      return false;
    }
  }
  return true;
}

aclnnStatus CheckTensor(const aclTensor* tensor,
                        int64_t rows,
                        int64_t columns,
                        bool nz,
                        const char* name) {
  CHECK_COND(tensor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s 不能为空。", name);
  CHECK_COND(tensor->GetData() != nullptr &&
                 tensor->GetPlacement() == gert::kOnDeviceHbm &&
                 reinterpret_cast<uintptr_t>(tensor->GetData()) % 32 == 0,
             ACLNN_ERR_PARAM_INVALID,
             "%s 须位于 NPU HBM，数据地址非空且32字节对齐。",
             name);
  CHECK_COND(tensor->GetDataType() == op::DataType::DT_BF16,
             ACLNN_ERR_PARAM_INVALID,
             "%s 须为 BF16。",
             name);
  const auto expected_format =
      nz ? op::Format::FORMAT_FRACTAL_NZ : op::Format::FORMAT_ND;
  CHECK_COND(tensor->GetStorageFormat() == expected_format,
             ACLNN_ERR_PARAM_INVALID,
             "%s 存储格式不符合 ND/NZ 约定。",
             name);
  CHECK_COND(HasShape(tensor->GetViewShape(), {rows, columns}),
             ACLNN_ERR_PARAM_INVALID,
             "%s 逻辑形状不符合 M16/K2048、N512+N1 约定。",
             name);
  const auto& strides = tensor->GetViewStrides();
  CHECK_COND(tensor->GetViewOffset() == 0 && strides.size() == 2 &&
                 strides.data()[0] == columns && strides.data()[1] == 1,
             ACLNN_ERR_PARAM_INVALID,
             "%s 须为零偏移且逻辑连续的二维张量。",
             name);
  // Nnopbase replaces this raw storage shape with a logical 2D view before
  // invoking tiling. Validate NZ padding here, including the scalar's N16.
  const bool valid_storage =
      nz ? HasShape(tensor->GetStorageShape(),
                    {(columns + 15) / 16, rows / 16, 16, 16})
         : HasShape(tensor->GetStorageShape(), {rows, columns});
  CHECK_COND(valid_storage,
             ACLNN_ERR_PARAM_INVALID,
             "%s 物理形状不符合 ND 或 NZ[N1,K1,K0,N0] 约定。",
             name);
  return ACLNN_SUCCESS;
}

bool OutputsAreDisjoint(const aclTensor* const* tensors) {
  constexpr uint64_t bytes[] = {16 * 2048 * sizeof(uint16_t),
                                2048 * 512 * sizeof(uint16_t),
                                2048 * 16 * sizeof(uint16_t),
                                16 * 512 * sizeof(uint16_t),
                                16 * sizeof(uint16_t)};
  uintptr_t begin[5], end[5];
  for (size_t i = 0; i < 5; ++i) {
    begin[i] = reinterpret_cast<uintptr_t>(tensors[i]->GetData());
    if (begin[i] > std::numeric_limits<uintptr_t>::max() - bytes[i]) {
      return false;
    }
    end[i] = begin[i] + bytes[i];
  }
  for (size_t output = 3; output < 5; ++output) {
    for (size_t other = 0; other < output; ++other) {
      if (begin[output] < end[other] && begin[other] < end[output]) {
        return false;
      }
    }
  }
  return true;
}
}  // namespace

extern "C" aclnnStatus aclnnSharedExpertMatmulNzGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* gateUp,
    const aclTensor* scalar,
    const aclTensor* gateUpOut,
    const aclTensor* scalarOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor) {
  CHECK_COND(workspaceSize != nullptr && executor != nullptr,
             ACLNN_ERR_PARAM_NULLPTR,
             "workspaceSize 和 executor 不能为空。");
  *workspaceSize = 0;
  *executor = nullptr;
  const aclTensor* tensors[] = {x, gateUp, scalar, gateUpOut, scalarOut};
  const char* names[] = {"x", "gate_up", "scalar", "gate_up_out", "scalar_out"};
  const int64_t rows[] = {16, 2048, 2048, 16, 16};
  const int64_t columns[] = {2048, 512, 1, 512, 1};
  for (size_t i = 0; i < 5; ++i) {
    const aclnnStatus status = CheckTensor(
        tensors[i], rows[i], columns[i], i == 1 || i == 2, names[i]);
    if (status != ACLNN_SUCCESS) {
      return status;
    }
  }
  CHECK_COND(OutputsAreDisjoint(tensors),
             ACLNN_ERR_PARAM_INVALID,
             "两个输出的存储须分别独立，并与所有输入分离。");
  // Preserve the original NZ addresses; no format or contiguous copy is added.
  return aclnnInnerSharedExpertMatmulNzGetWorkspaceSize(
      x, gateUp, scalar, gateUpOut, scalarOut, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnSharedExpertMatmulNz(void* workspace,
                                                 uint64_t workspaceSize,
                                                 aclOpExecutor* executor,
                                                 aclrtStream stream) {
  CHECK_COND(
      executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "executor 不能为空。");
  return aclnnInnerSharedExpertMatmulNz(
      workspace, workspaceSize, executor, stream);
}
