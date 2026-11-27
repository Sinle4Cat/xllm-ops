/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "shared_expert_matmul_nz_tiling.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string>

#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus Reject(const char* reason) {
  std::fprintf(stderr, "SharedExpertMatmulNz: %s\n", reason);
  return ge::GRAPH_FAILED;
}

bool HasShape(const gert::Shape& shape,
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

bool HasFormat(const gert::CompileTimeTensorDesc* desc, ge::Format format) {
  return desc != nullptr && desc->GetDataType() == ge::DT_BF16 &&
         ge::GetPrimaryFormat(desc->GetStorageFormat()) == format;
}

bool HasNzStorageShape(const gert::StorageShape& shape, int64_t columns) {
  // ACLNN/Nnopbase normalizes a private-format input to the logical 2D
  // storage view. The public ACLNN wrapper validates the raw 4D storage
  // before that normalization. Direct GE callers retain the 4D shape.
  return HasShape(shape.GetStorageShape(), {2048, columns}) ||
         HasShape(shape.GetStorageShape(), {(columns + 15) / 16, 128, 16, 16});
}

ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr || context->GetPlatformInfo() == nullptr) {
    return Reject("缺少 tiling context 或芯片平台信息");
  }
  for (size_t i = 0; i < 3; ++i) {
    if (context->GetInputShape(i) == nullptr ||
        !HasFormat(context->GetInputDesc(i),
                   i == 0 ? ge::FORMAT_ND : ge::FORMAT_FRACTAL_NZ)) {
      return Reject("输入须为 BF16；x 使用 ND，权重使用 FRACTAL_NZ");
    }
  }
  for (size_t i = 0; i < 2; ++i) {
    if (context->GetOutputShape(i) == nullptr ||
        !HasFormat(context->GetOutputDesc(i), ge::FORMAT_ND)) {
      return Reject("两个输出均须为 BF16 ND");
    }
  }

  // The logical matrices are B[K,N]. NZ is [ceil(N/16),K/16,K0,N0].
  const auto* x = context->GetInputShape(0);
  const auto* gate_up = context->GetInputShape(1);
  const auto* scalar = context->GetInputShape(2);
  const auto* gate_up_out = context->GetOutputShape(0);
  const auto* scalar_out = context->GetOutputShape(1);
  if (!HasShape(x->GetOriginShape(), {16, 2048}) ||
      !HasShape(x->GetStorageShape(), {16, 2048}) ||
      !HasShape(gate_up->GetOriginShape(), {2048, 512}) ||
      !HasNzStorageShape(*gate_up, 512) ||
      !HasShape(scalar->GetOriginShape(), {2048, 1}) ||
      !HasNzStorageShape(*scalar, 1) ||
      !HasShape(gate_up_out->GetOriginShape(), {16, 512}) ||
      !HasShape(gate_up_out->GetStorageShape(), {16, 512}) ||
      !HasShape(scalar_out->GetOriginShape(), {16, 1}) ||
      !HasShape(scalar_out->GetStorageShape(), {16, 1})) {
    return Reject("逻辑或物理 shape 超出 M16/K2048、N512+N1 约定");
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  // CANN 9.1 may map the 9382 enum to ASCEND910B; use the device name.
  std::string soc_name;
  if (!context->GetPlatformInfo()->GetPlatformResWithLock(
          "version", "SoC_version", soc_name) ||
      soc_name != "Ascend910_9382") {
    return Reject("仅支持 Ascend910_9382 平台");
  }
  if (platform.GetCoreNumAic() < 2) {
    return Reject("至少需要两个 AIC，末核用于单列投影");
  }
  const uint32_t panel_cores =
      std::min<uint32_t>(platform.GetCoreNumAic() - 1, 32);
  SharedExpertMatmulNzTilingData tiling;
  tiling.set_panel_cores(panel_cores);
  auto* buffer = context->GetRawTilingData();
  if (buffer == nullptr || buffer->GetData() == nullptr ||
      buffer->GetCapacity() < tiling.GetDataSize()) {
    return Reject("tiling 元数据缓冲区不足");
  }
  tiling.SaveToBuffer(buffer->GetData(), buffer->GetCapacity());
  buffer->SetDataSize(tiling.GetDataSize());
  context->SetTilingKey(0);
  // Reserve the last AIC for the independent scalar projection.
  context->SetBlockDim(panel_cores + 1);
  auto* workspace = context->GetWorkspaceSizes(1);
  if (workspace == nullptr) {
    return Reject("缺少 workspace 元数据缓冲区");
  }
  workspace[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(SharedExpertMatmulNz).Tiling(TilingFunc);
}  // namespace optiling
