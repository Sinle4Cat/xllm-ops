/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "matmul_nz_decode_contract.h"
#include "matmul_nz_decode_tiling.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string>

#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

ge::graphStatus reject(const char* message) {
  std::fprintf(stderr, "MatmulNzDecode: %s\n", message);
  return ge::GRAPH_FAILED;
}

bool has_shape(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) {
    return false;
  }
  size_t index = 0;
  for (const auto dim : dims) {
    if (shape.GetDim(index++) != dim) {
      return false;
    }
  }
  return true;
}

std::string shape_string(const gert::Shape& shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.GetDimNum(); ++i) {
    if (i != 0) {
      result += ",";
    }
    result += std::to_string(shape.GetDim(i));
  }
  return result + "]";
}

template <class StorageShape, class TensorDesc>
void log_tensor(const char* name,
                const StorageShape* shape,
                const TensorDesc* desc) {
  std::fprintf(stderr,
               "MatmulNzDecode %s: origin=%s storage=%s "
               "origin_format=%d storage_format=%d dtype=%d\n",
               name,
               shape_string(shape->GetOriginShape()).c_str(),
               shape_string(shape->GetStorageShape()).c_str(),
               static_cast<int>(desc->GetOriginFormat()),
               static_cast<int>(desc->GetStorageFormat()),
               static_cast<int>(desc->GetDataType()));
}

struct KernelConfig {
  uint64_t key;
  uint32_t tasks;
};

KernelConfig select_kernel(uint32_t k, uint32_t n) {
  if (k == 256) {
    // Full-K resident compact blocks, balanced over N16 panels.
    return {0, n / 16};
  }
  if (n == 1) {
    return {4, 1};
  }
  if (n == 32 || n == 256) {
    return {1, n / 16};
  }
  if (n == 2048) {
    return {2, n / 128};
  }
  // Both N4608 and N6144 use the selected BN256/K64 triple-buffer path.
  return {3, n / 256};
}

ge::graphStatus tiling_func(gert::TilingContext* context) {
  if (context == nullptr) {
    return reject("缺少 tiling context");
  }
  const auto* x = context->GetInputShape(0);
  const auto* weight = context->GetInputShape(1);
  const auto* y = context->GetOutputShape(0);
  const auto* x_desc = context->GetInputDesc(0);
  const auto* weight_desc = context->GetInputDesc(1);
  const auto* y_desc = context->GetOutputDesc(0);
  if (x == nullptr || weight == nullptr || y == nullptr || x_desc == nullptr ||
      weight_desc == nullptr || y_desc == nullptr) {
    return reject("缺少输入或输出 shape/descriptor");
  }
  if (x_desc->GetDataType() != ge::DT_BF16 ||
      weight_desc->GetDataType() != ge::DT_BF16 ||
      y_desc->GetDataType() != ge::DT_BF16) {
    return reject("x、weight、y 均须为 BF16");
  }
  if (ge::GetPrimaryFormat(x_desc->GetStorageFormat()) != ge::FORMAT_ND ||
      ge::GetPrimaryFormat(weight_desc->GetStorageFormat()) !=
          ge::FORMAT_FRACTAL_NZ ||
      ge::GetPrimaryFormat(y_desc->GetStorageFormat()) != ge::FORMAT_ND) {
    return reject("x/y 须为 ND，weight 须为 FRACTAL_NZ");
  }
  const auto& x_origin = x->GetOriginShape();
  const auto& weight_origin = weight->GetOriginShape();
  if (x_origin.GetDimNum() != 2 || weight_origin.GetDimNum() != 2 ||
      x_origin.GetDim(0) != matmul_nz_decode::kM ||
      x_origin.GetDim(1) != weight_origin.GetDim(0)) {
    return reject("逻辑 shape 须为 x[16,K]、weight[K,N]");
  }
  const int64_t k_dim = x_origin.GetDim(1);
  const int64_t n_dim = weight_origin.GetDim(1);
  if (!matmul_nz_decode::supported_shape(k_dim, n_dim)) {
    return reject("K/N 组合超出已登记的七种 shape");
  }
  const int64_t n_panels = (n_dim + matmul_nz_decode::kFractal - 1) /
                           matmul_nz_decode::kFractal;
  // NNOP base presents private-NZ tensors to GERT with a normalized 2D
  // storage view. The public ACLNN wrapper validates the raw 4D allocation.
  const bool weight_storage_ok =
      has_shape(weight->GetStorageShape(), {k_dim, n_dim}) ||
      has_shape(weight->GetStorageShape(), {n_panels, k_dim / 16, 16, 16});
  if (!has_shape(x->GetStorageShape(), {matmul_nz_decode::kM, k_dim}) ||
      !weight_storage_ok ||
      !has_shape(y->GetOriginShape(), {matmul_nz_decode::kM, n_dim}) ||
      !has_shape(y->GetStorageShape(), {matmul_nz_decode::kM, n_dim})) {
    log_tensor("x", x, x_desc);
    log_tensor("weight", weight, weight_desc);
    log_tensor("y", y, y_desc);
    std::fprintf(stderr,
                 "MatmulNzDecode expected: x=[16,%lld] "
                 "weight_nz=[%lld,%lld,16,16] y=[16,%lld]\n",
                 static_cast<long long>(k_dim),
                 static_cast<long long>(n_panels),
                 static_cast<long long>(k_dim / 16),
                 static_cast<long long>(n_dim));
    return reject("物理 shape 须与 ND 和 NZ[N1,K1,K0,N0] 轴顺序一致");
  }
  if (context->GetPlatformInfo() == nullptr) {
    return reject("缺少芯片平台信息");
  }
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  // CANN 9.1 maps 9382 to the ASCEND910B enum. Use the actual SoC name.
  std::string soc_name;
  if (!context->GetPlatformInfo()->GetPlatformResWithLock(
          "version", "SoC_version", soc_name) ||
      soc_name != "Ascend910_9382") {
    return reject("仅支持 Ascend910_9382 的生产路径");
  }
  const uint32_t aic_cores = platform.GetCoreNumAic();
  if (aic_cores == 0) {
    return reject("芯片未提供可用 AIC");
  }
  const auto k = static_cast<uint32_t>(k_dim);
  const auto n = static_cast<uint32_t>(n_dim);
  const auto config = select_kernel(k, n);
  const uint32_t active_cores = std::min(aic_cores, config.tasks);

  MatmulNzDecodeTilingData data;
  data.set_m(matmul_nz_decode::kM);
  data.set_k(k);
  data.set_n(n);
  data.set_active_cores(active_cores);
  auto* raw = context->GetRawTilingData();
  auto* workspace_sizes = context->GetWorkspaceSizes(1);
  if (raw == nullptr || raw->GetData() == nullptr ||
      raw->GetCapacity() < data.GetDataSize() || workspace_sizes == nullptr) {
    return reject("tiling 或 workspace 元数据缓冲区不足");
  }
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetTilingKey(config.key);
  context->SetBlockDim(active_cores);
  // All intermediates stay in on-chip memory. Reserve only CANN's system area.
  workspace_sizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(MatmulNzDecode).Tiling(tiling_func);

}  // namespace optiling
