/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_prefill_op_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>

#include "log/ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// This implementation include depends on the complete CANN host declarations.
#include "mega_gdn_prefill_op_tiling_a5.inc"

namespace {
constexpr uint64_t kAlignBytes = 512;
constexpr uint64_t kHeadDim = 128;
constexpr uint64_t kChunkSize = 128;
constexpr uint64_t kDtypeBytes = 2;
constexpr uint64_t kFloatBytes = 4;
// Reserve the largest per-core H-workspace skew used by the compiled kernel.
constexpr uint64_t kHWorkspacePadBytes = 8192;
constexpr uint64_t kHWorkspaceAlignmentBytes = 16 * 1024 * 1024;
constexpr uint64_t kHWorkspaceMaxPhaseBytes = 8 * 1024 * 1024;
constexpr uint32_t kPreferredBaseDim = 3072;
constexpr uint32_t kPackedHeadDim = 128;
constexpr uint64_t kA2A3StreamWindowTokens = 8192;

enum class GdnTargetArch : uint32_t {
  A2A3 = 0,
  A5 = 1,
};

struct GdnArchPolicy {
  GdnTargetArch target;
};

bool ResolveArchPolicy(platform_ascendc::SocVersion soc_version,
                       GdnArchPolicy* policy) {
  if (policy == nullptr) {
    return false;
  }
  switch (soc_version) {
    case platform_ascendc::SocVersion::ASCEND910B:
    case platform_ascendc::SocVersion::ASCEND910_93:
      *policy = {GdnTargetArch::A2A3};
      return true;
    case platform_ascendc::SocVersion::ASCEND950:
      *policy = {GdnTargetArch::A5};
      return true;
    default:
      return false;
  }
}

enum InputIndex {
  MIXED_QKV_INDEX = 0,
  B_INDEX,
  A_INDEX,
  Z_INDEX,
  CONV_WEIGHT_INDEX,
  CONV_STATE_INDEX,
  A_LOG_INDEX,
  DT_BIAS_INDEX,
  CONV_STATE_READ_INDICES_INDEX,
  CONV_STATE_WRITE_INDICES_INDEX,
  SSM_STATE_READ_INDICES_INDEX,
  SSM_STATE_WRITE_INDICES_INDEX,
  SSM_CACHE_INDEX,
  MASK_LOWER_INDEX,
  MASK_FULL_INDEX,
  MINUS_IDENTITY_INDEX,
  CU_SEQLENS_INDEX,
  NORM_WEIGHT_INDEX,
};

uint32_t CeilDiv(uint32_t value, uint32_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

struct ConvChannelTiling {
  uint32_t base_dim;
  uint32_t base_dim_count;
};

ConvChannelTiling ResolveConvChannelTiling(uint32_t conv_dim,
                                           const GdnArchPolicy& policy,
                                           uint32_t vector_task_count) {
  if (policy.target != GdnTargetArch::A5) {
    constexpr uint32_t kA2A3MaxBaseDim = 4096;
    if (conv_dim <= kA2A3MaxBaseDim) {
      return {conv_dim, 1};
    }
    if (conv_dim == 5120) {
      return {kPreferredBaseDim, 2};
    }
    const uint32_t base_dim = std::min<uint32_t>(conv_dim, kA2A3MaxBaseDim);
    return {base_dim, CeilDiv(conv_dim, base_dim)};
  }

  // Select the smallest factor of the schedulable AIV count that keeps a
  // channel tile within the causal-conv UB limit. This preserves a complete
  // AIV grid on different core-count SKUs, while packed-head alignment keeps
  // Q/K head-normalization boundaries intact.
  for (uint32_t channel_count = 1; channel_count <= vector_task_count;
       ++channel_count) {
    if (vector_task_count % channel_count != 0) {
      continue;
    }
    uint32_t base_dim = CeilDiv(conv_dim, channel_count);
    base_dim = CeilDiv(base_dim, kPackedHeadDim) * kPackedHeadDim;
    if (base_dim > kPreferredBaseDim ||
        CeilDiv(conv_dim, base_dim) != channel_count) {
      continue;
    }
    return {base_dim, channel_count};
  }

  // Shape validation currently caps the packed QKV width below the range
  // that reaches this fallback. Keep a complete, correctness-first tiling
  // for future larger shapes instead of returning a partial AIV grid.
  const uint32_t base_dim = std::min<uint32_t>(conv_dim, kPreferredBaseDim);
  return {base_dim, CeilDiv(conv_dim, base_dim)};
}

uint64_t AlignWorkspace(uint64_t bytes) {
  return (bytes + kAlignBytes - 1) / kAlignBytes * kAlignBytes;
}

bool IsSupportedHeadCount(uint32_t heads) {
  switch (heads) {
    case 1:
    case 2:
    case 3:
    case 4:
    case 6:
    case 8:
    case 12:
    case 16:
    case 24:
    case 32:
    case 48:
    case 64:
      return true;
    default:
      return false;
  }
}

bool HasShape(const gert::StorageShape* storage_shape,
              std::initializer_list<int64_t> dims) {
  if (storage_shape == nullptr) {
    return false;
  }
  const auto& shape = storage_shape->GetOriginShape();
  if (shape.GetDimNum() != dims.size()) {
    return false;
  }
  size_t index = 0;
  for (const int64_t dim : dims) {
    if (dim >= 0 && shape.GetDim(index) != dim) {
      return false;
    }
    ++index;
  }
  return true;
}

std::string ShapeToStr(const gert::Shape& shape) {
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

std::string ExpectedDimsToStr(std::initializer_list<int64_t> dims) {
  std::ostringstream oss;
  oss << "[";
  size_t i = 0;
  for (const int64_t d : dims) {
    if (i++ > 0) {
      oss << ", ";
    }
    if (d < 0) {
      oss << "*";
    } else {
      oss << d;
    }
  }
  oss << "]";
  return oss.str();
}

std::string DtypeToStr(ge::DataType dtype) {
  switch (dtype) {
    case ge::DT_FLOAT: return "FLOAT32";
    case ge::DT_FLOAT16: return "FLOAT16";
    case ge::DT_BF16: return "BF16";
    case ge::DT_INT32: return "INT32";
    case ge::DT_INT64: return "INT64";
    case ge::DT_BOOL: return "BOOL";
    case ge::DT_UINT8: return "UINT8";
    default: return "DataType(" + std::to_string(static_cast<int>(dtype)) + ")";
  }
}

template <typename T>
T ReadOptAttr(const gert::RuntimeAttrs* attrs, size_t index, T default_value) {
  if (attrs == nullptr) {
    return default_value;
  }
  const T* ptr = attrs->GetAttrPointer<T>(index);
  return ptr != nullptr ? *ptr : default_value;
}

bool CheckInputShape(gert::TilingContext* context,
                     const char* input_name,
                     const gert::StorageShape* storage_shape,
                     std::initializer_list<int64_t> expected) {
  if (__builtin_expect(storage_shape == nullptr, 0)) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input '%s' shape is nullptr", input_name);
    return false;
  }
  if (__builtin_expect(!HasShape(storage_shape, expected), 0)) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input '%s' shape mismatch: got %s, expected %s",
              input_name,
              ShapeToStr(storage_shape->GetOriginShape()).c_str(),
              ExpectedDimsToStr(expected).c_str());
    return false;
  }
  return true;
}

uint64_t CalcUserWorkspaceBytes(uint32_t block_dim,
                                uint32_t matrices,
                                uint32_t batch_size,
                                uint32_t tokens,
                                uint32_t heads,
                                uint32_t conv_dim,
                                uint32_t conv_state_len) {
  // Stage-disjoint lifetime aliasing + kernel-internal chunk-window streaming for A2/A3:
  //   - packed_qkv_compute: [q, k, v]; v slice is reused as v_new after WY
  //   - g_ptr: reused as g_t after cumsum
  //   - slot_a_matrix: reused across compact_conv_state_snapshot -> a_matrix -> w
  //   - slot_a_inv: reused across a_inv (and group KK cache) -> s
  //   - h_ws (4 tiles/blk): reused as o_ws_{qk,qs,gated} (3 tiles/blk) after H
  //   - when batch_size == 1 and tokens > kA2A3StreamWindowTokens, cap workspace
  //     at kA2A3StreamWindowTokens + FP32 carry state + 2-slot cu_seqlens.
  constexpr uint64_t kHActualPadBytes = 512;
  const bool use_stream_windows =
      (batch_size == 1 && static_cast<uint64_t>(tokens) > kA2A3StreamWindowTokens);
  const uint64_t eff_tokens =
      use_stream_windows ? kA2A3StreamWindowTokens : static_cast<uint64_t>(tokens);
  const uint64_t eff_matrices =
      use_stream_windows ? ((kA2A3StreamWindowTokens / kChunkSize) * heads)
                         : static_cast<uint64_t>(matrices);
  uint64_t bytes = 0;
  bytes += AlignWorkspace(eff_tokens * conv_dim * kDtypeBytes);
  bytes += AlignWorkspace(eff_tokens * heads * kFloatBytes);
  bytes += AlignWorkspace(eff_tokens * heads * kDtypeBytes);
  bytes += AlignWorkspace(3 * kChunkSize * kChunkSize * kDtypeBytes);
  bytes += AlignWorkspace(eff_tokens * heads * kFloatBytes);
  bytes += AlignWorkspace(eff_tokens * heads * kDtypeBytes);
  const uint64_t conv_snap_bytes =
      static_cast<uint64_t>(batch_size) * conv_state_len * conv_dim * kDtypeBytes;
  const uint64_t token_mat_bytes = eff_tokens * heads * kChunkSize * kDtypeBytes;
  // 64 KiB per (chunk, head) slot on A2/A3: BF16 S_i in first 32 KiB,
  // overwritten in-place by FP32 precomputed Q@S (64 KiB) during chunk_h.
  const uint64_t s_mat_bytes = eff_matrices * kHeadDim * kHeadDim * kFloatBytes;
  bytes += AlignWorkspace(std::max(conv_snap_bytes, token_mat_bytes));
  bytes += AlignWorkspace(std::max(token_mat_bytes, s_mat_bytes));
  bytes += AlignWorkspace(eff_tokens * heads * kHeadDim * kDtypeBytes);
  const uint64_t tile_bytes = kChunkSize * kChunkSize * kDtypeBytes;
  const uint64_t fp32_tile_bytes = kChunkSize * kChunkSize * kFloatBytes;
  // A2/A3 FP32 mailboxes: kkt_ws + wy_a1 (FP32) + wy_a2 (BF16) = 163,840 B/blk;
  // h_ws (2 FP32 + 2 BF16 padded tiles = 198,656 B/blk) aliases O slot-0
  // (163,840 B/blk), and contiguous kkt_ws+h_ws (362,496 B/blk) fits paired H (330,752 B/blk).
  bytes += AlignWorkspace(
      static_cast<uint64_t>(block_dim) *
      (2 * tile_bytes + fp32_tile_bytes + tile_bytes));
  const uint64_t h_ws_per_block =
      2 * (fp32_tile_bytes + kHActualPadBytes) +
      2 * (tile_bytes + kHActualPadBytes);
  bytes += AlignWorkspace(static_cast<uint64_t>(block_dim) * h_ws_per_block);
  constexpr uint64_t kFp16SafeFlagStrideBytes = 64;
  // 2*block_dim AIV flag lines + block_dim block-private AIC handoff lines.
  bytes += AlignWorkspace(
      static_cast<uint64_t>(block_dim) * 3ull * kFp16SafeFlagStrideBytes);
  if (use_stream_windows) {
    bytes += AlignWorkspace(static_cast<uint64_t>(heads) * kHeadDim * kHeadDim *
                            kFloatBytes);
    bytes += AlignWorkspace(2 * 64);
  }
  return bytes;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto* platform_info = context->GetPlatformInfo();
  if (platform_info == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] context->GetPlatformInfo() is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(platform_info);
  if (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
    return gdn_a5_backend::optiling::TilingFunc(context);
  }

  GdnArchPolicy arch_policy{};
  if (!ResolveArchPolicy(platform.GetSocVersion(), &arch_policy)) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] unsupported SocVersion=%d (supported: ASCEND910B, ASCEND910_93, ASCEND950)",
              static_cast<int>(platform.GetSocVersion()));
    return ge::GRAPH_FAILED;
  }
  const uint32_t aic_core_count = platform.GetCoreNumAic();
  const uint32_t aiv_core_count = platform.GetCoreNumAiv();
  if (aic_core_count == 0 || aiv_core_count == 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid core count: aic=%u, aiv=%u (both must be > 0)",
              static_cast<unsigned int>(aic_core_count),
              static_cast<unsigned int>(aiv_core_count));
    return ge::GRAPH_FAILED;
  }
  const uint32_t block_dim = aic_core_count;
  // AscendC::GetBlockIdx() is already flattened on the AIV side of a MIX
  // kernel, so every platform AIV is an independently schedulable task.
  const uint32_t vector_task_count = aiv_core_count;
  if (vector_task_count == 0) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] invalid vector_task_count=0");
    return ge::GRAPH_FAILED;
  }

  const auto* mixed_storage = context->GetInputShape(MIXED_QKV_INDEX);
  const auto* b_storage = context->GetInputShape(B_INDEX);
  if (mixed_storage == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'mixed_qkv' (index 0) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (b_storage == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'b' (index 1) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  const auto& mixed = mixed_storage->GetOriginShape();
  const auto& b = b_storage->GetOriginShape();
  if (mixed.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input 'mixed_qkv' rank must be 2 ([tokens, conv_dim]), got %zu with shape %s",
              mixed.GetDimNum(), ShapeToStr(mixed).c_str());
    return ge::GRAPH_FAILED;
  }
  if (b.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input 'b' rank must be 2 ([tokens, num_heads]), got %zu with shape %s",
              b.GetDimNum(), ShapeToStr(b).c_str());
    return ge::GRAPH_FAILED;
  }

  const int64_t tokens64 = mixed.GetDim(0);
  const int64_t conv_dim64 = mixed.GetDim(1);
  const int64_t heads64 = b.GetDim(1);
  if (tokens64 <= 0 || tokens64 > std::numeric_limits<uint32_t>::max()) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid tokens=%lld from mixed_qkv%s (must be in [1, %u])",
              static_cast<long long>(tokens64), ShapeToStr(mixed).c_str(),
              static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
    return ge::GRAPH_FAILED;
  }
  if (conv_dim64 <= 0 || conv_dim64 > std::numeric_limits<uint32_t>::max()) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid conv_dim=%lld from mixed_qkv%s (must be in [1, %u])",
              static_cast<long long>(conv_dim64), ShapeToStr(mixed).c_str(),
              static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
    return ge::GRAPH_FAILED;
  }
  if (conv_dim64 % kHeadDim != 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] conv_dim=%lld from mixed_qkv%s must be divisible by head_dim=%llu",
              static_cast<long long>(conv_dim64), ShapeToStr(mixed).c_str(),
              static_cast<unsigned long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  if (b.GetDim(0) != tokens64) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input 'b' dim[0]=%lld does not match mixed_qkv tokens=%lld (b=%s, mixed_qkv=%s)",
              static_cast<long long>(b.GetDim(0)), static_cast<long long>(tokens64),
              ShapeToStr(b).c_str(), ShapeToStr(mixed).c_str());
    return ge::GRAPH_FAILED;
  }
  if (heads64 <= 0 || heads64 > 64) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid num_heads=%lld from b%s (must be in [1, 64])",
              static_cast<long long>(heads64), ShapeToStr(b).c_str());
    return ge::GRAPH_FAILED;
  }

  const int64_t qk_head_axes = conv_dim64 / kHeadDim - heads64;
  if (qk_head_axes <= 0 || qk_head_axes % 2 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid Q/K head width: conv_dim=%lld, num_heads=%lld -> qk_head_axes=(conv_dim/128 - num_heads)=%lld (must be positive and even: 2 * num_key_heads)",
              static_cast<long long>(conv_dim64), static_cast<long long>(heads64),
              static_cast<long long>(qk_head_axes));
    return ge::GRAPH_FAILED;
  }
  const uint32_t tokens = static_cast<uint32_t>(tokens64);
  const uint32_t conv_dim = static_cast<uint32_t>(conv_dim64);
  const uint32_t heads = static_cast<uint32_t>(heads64);
  const uint32_t key_heads = static_cast<uint32_t>(qk_head_axes / 2);
  if (!IsSupportedHeadCount(heads)) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] unsupported num_heads=%u (supported: {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64})",
              static_cast<unsigned int>(heads));
    return ge::GRAPH_FAILED;
  }
  if (key_heads == 0 || heads % key_heads != 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid head geometry: num_heads=%u, num_key_heads=%u (require num_key_heads > 0 and num_heads %% num_key_heads == 0)",
              static_cast<unsigned int>(heads), static_cast<unsigned int>(key_heads));
    return ge::GRAPH_FAILED;
  }

  // A5's MIX SYNCALL contract requires the complete physical MIX block set.
  // Stage kernels already use grid-stride ownership, so blocks without a
  // head task still participate in every barrier and safely remain idle.

  const auto* cu_seqlens_storage = context->GetInputShape(CU_SEQLENS_INDEX);
  if (cu_seqlens_storage == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'cu_seqlens' (index 16) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  const auto& cu_seqlens = cu_seqlens_storage->GetOriginShape();
  if (cu_seqlens.GetDimNum() != 1) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input 'cu_seqlens' rank must be 1 ([batch_size + 1]), got %zu with shape %s",
              cu_seqlens.GetDimNum(), ShapeToStr(cu_seqlens).c_str());
    return ge::GRAPH_FAILED;
  }
  if (cu_seqlens.GetDim(0) < 2 ||
      cu_seqlens.GetDim(0) - 1 >
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] input 'cu_seqlens' length=%lld invalid (must be >= 2 and batch_size <= %u)",
              static_cast<long long>(cu_seqlens.GetDim(0)),
              static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
    return ge::GRAPH_FAILED;
  }
  const int64_t batch_size64 = cu_seqlens.GetDim(0) - 1;
  const uint32_t batch_size = static_cast<uint32_t>(batch_size64);

  const auto* conv_state_storage = context->GetInputShape(CONV_STATE_INDEX);
  const auto* ssm_cache_storage = context->GetInputShape(SSM_CACHE_INDEX);
  if (conv_state_storage == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'conv_state' (index 5) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (ssm_cache_storage == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'ssm_cache' (index 12) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  const auto* attrs_pre = context->GetAttrs();
  const int64_t conv_slot_stride_attr = ReadOptAttr<int64_t>(attrs_pre, 2, 0);
  const int64_t ssm_slot_stride_attr  = ReadOptAttr<int64_t>(attrs_pre, 3, 0);
  const int64_t conv_slots_attr       = ReadOptAttr<int64_t>(attrs_pre, 4, 0);
  const int64_t conv_len_attr         = ReadOptAttr<int64_t>(attrs_pre, 5, 0);
  const int64_t ssm_slots_attr        = ReadOptAttr<int64_t>(attrs_pre, 6, 0);
  const bool global_null_attr         = ReadOptAttr<bool>(attrs_pre, 7, false);
  if (conv_slot_stride_attr < 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] attr 'conv_slot_stride'=%lld must be >= 0",
              static_cast<long long>(conv_slot_stride_attr));
    return ge::GRAPH_FAILED;
  }
  if (ssm_slot_stride_attr < 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] attr 'ssm_slot_stride'=%lld must be >= 0",
              static_cast<long long>(ssm_slot_stride_attr));
    return ge::GRAPH_FAILED;
  }
  const bool paged_bank = (conv_slot_stride_attr > 0 || ssm_slot_stride_attr > 0);
  const auto& conv_state = conv_state_storage->GetOriginShape();
  const auto& ssm_cache = ssm_cache_storage->GetOriginShape();
  int64_t conv_slots64 = 0, conv_len64 = 0, ssm_slots64 = 0;
  if (paged_bank) {
    conv_slots64 = conv_slots_attr;
    conv_len64   = conv_len_attr;
    ssm_slots64  = ssm_slots_attr;
    if (conv_state.GetDimNum() != 1) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] input 'conv_state' must be 1D flat bank when conv_slot_stride=%lld/ssm_slot_stride=%lld > 0, got %s",
                static_cast<long long>(conv_slot_stride_attr),
                static_cast<long long>(ssm_slot_stride_attr),
                ShapeToStr(conv_state).c_str());
      return ge::GRAPH_FAILED;
    }
    if (ssm_cache.GetDimNum() != 1) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] input 'ssm_cache' must be 1D flat bank when conv_slot_stride=%lld/ssm_slot_stride=%lld > 0, got %s",
                static_cast<long long>(conv_slot_stride_attr),
                static_cast<long long>(ssm_slot_stride_attr),
                ShapeToStr(ssm_cache).c_str());
      return ge::GRAPH_FAILED;
    }
    if (conv_slots64 <= 0 ||
        conv_slots64 > std::numeric_limits<int32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'conv_state_slots'=%lld invalid (must be in [1, %d])",
                static_cast<long long>(conv_slots64),
                std::numeric_limits<int32_t>::max());
      return ge::GRAPH_FAILED;
    }
    if (conv_len64 < 3 ||
        conv_len64 > std::numeric_limits<uint32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'conv_state_len'=%lld invalid (must be in [3, %u])",
                static_cast<long long>(conv_len64),
                static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
      return ge::GRAPH_FAILED;
    }
    if (ssm_slots64 <= 0 ||
        ssm_slots64 > std::numeric_limits<int32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'ssm_state_slots'=%lld invalid (must be in [1, %d])",
                static_cast<long long>(ssm_slots64),
                std::numeric_limits<int32_t>::max());
      return ge::GRAPH_FAILED;
    }
    int64_t conv_slot_width = 0;
    if (__builtin_mul_overflow(conv_len64, conv_dim64, &conv_slot_width)) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] conv_state_len(%lld) * conv_dim(%lld) overflows int64",
                static_cast<long long>(conv_len64), static_cast<long long>(conv_dim64));
      return ge::GRAPH_FAILED;
    }
    if (conv_slot_stride_attr < conv_slot_width) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'conv_slot_stride'=%lld < conv_state_len(%lld) * conv_dim(%lld) = %lld",
                static_cast<long long>(conv_slot_stride_attr),
                static_cast<long long>(conv_len64),
                static_cast<long long>(conv_dim64),
                static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    if (conv_slot_stride_attr % 16 != 0) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'conv_slot_stride'=%lld elems (2B/elem) is not 32B-aligned (must be a multiple of 16 BF16 elements)",
                static_cast<long long>(conv_slot_stride_attr));
      return ge::GRAPH_FAILED;
    }
    const int64_t ssm_slot_width = heads64 * static_cast<int64_t>(kHeadDim * kHeadDim);
    if (ssm_slot_stride_attr < ssm_slot_width) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'ssm_slot_stride'=%lld < num_heads(%lld) * %llu * %llu = %lld",
                static_cast<long long>(ssm_slot_stride_attr),
                static_cast<long long>(heads64),
                static_cast<unsigned long long>(kHeadDim),
                static_cast<unsigned long long>(kHeadDim),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
    int64_t conv_slots_span = 0;
    int64_t min_conv_span = 0;
    if (__builtin_mul_overflow(conv_slots64 - 1, conv_slot_stride_attr, &conv_slots_span) ||
        __builtin_add_overflow(conv_slots_span, conv_slot_width, &min_conv_span)) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] required conv_state span overflows int64 (conv_slots=%lld, conv_slot_stride=%lld, slot_width=%lld)",
                static_cast<long long>(conv_slots64),
                static_cast<long long>(conv_slot_stride_attr),
                static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    if (conv_state.GetDim(0) < min_conv_span) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] input 'conv_state' len=%lld < required span=%lld ((conv_slots=%lld - 1) * conv_slot_stride=%lld + %lld)",
                static_cast<long long>(conv_state.GetDim(0)),
                static_cast<long long>(min_conv_span),
                static_cast<long long>(conv_slots64),
                static_cast<long long>(conv_slot_stride_attr),
                static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    int64_t ssm_slots_span = 0;
    int64_t min_ssm_span = 0;
    if (__builtin_mul_overflow(ssm_slots64 - 1, ssm_slot_stride_attr, &ssm_slots_span) ||
        __builtin_add_overflow(ssm_slots_span, ssm_slot_width, &min_ssm_span)) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] required ssm_cache span overflows int64 (ssm_slots=%lld, ssm_slot_stride=%lld, slot_width=%lld)",
                static_cast<long long>(ssm_slots64),
                static_cast<long long>(ssm_slot_stride_attr),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
    if (ssm_cache.GetDim(0) < min_ssm_span) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] input 'ssm_cache' len=%lld < required span=%lld ((ssm_slots=%lld - 1) * ssm_slot_stride=%lld + %lld)",
                static_cast<long long>(ssm_cache.GetDim(0)),
                static_cast<long long>(min_ssm_span),
                static_cast<long long>(ssm_slots64),
                static_cast<long long>(ssm_slot_stride_attr),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
  } else {
    if (conv_state.GetDimNum() != 3) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'conv_state' rank must be 3 ([conv_slots, conv_len, conv_dim]), got %zu with shape %s",
                conv_state.GetDimNum(), ShapeToStr(conv_state).c_str());
      return ge::GRAPH_FAILED;
    }
    if (conv_state.GetDim(0) <= 0 ||
        conv_state.GetDim(0) > std::numeric_limits<int32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'conv_state' dim[0] (slots)=%lld invalid (must be in [1, %d])",
                static_cast<long long>(conv_state.GetDim(0)),
                std::numeric_limits<int32_t>::max());
      return ge::GRAPH_FAILED;
    }
    if (conv_state.GetDim(1) < 3 ||
        conv_state.GetDim(1) > std::numeric_limits<uint32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'conv_state' dim[1] (conv_len)=%lld invalid (must be in [3, %u])",
                static_cast<long long>(conv_state.GetDim(1)),
                static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
      return ge::GRAPH_FAILED;
    }
    if (conv_state.GetDim(2) != conv_dim64) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'conv_state' dim[2]=%lld does not match conv_dim=%lld (conv_state=%s)",
                static_cast<long long>(conv_state.GetDim(2)),
                static_cast<long long>(conv_dim64),
                ShapeToStr(conv_state).c_str());
      return ge::GRAPH_FAILED;
    }
    if (ssm_cache.GetDimNum() != 4) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'ssm_cache' rank must be 4 ([ssm_slots, num_heads, 128, 128]), got %zu with shape %s",
                ssm_cache.GetDimNum(), ShapeToStr(ssm_cache).c_str());
      return ge::GRAPH_FAILED;
    }
    if (ssm_cache.GetDim(0) <= 0 ||
        ssm_cache.GetDim(0) > std::numeric_limits<int32_t>::max()) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp] input 'ssm_cache' dim[0] (slots)=%lld invalid (must be in [1, %d])",
                static_cast<long long>(ssm_cache.GetDim(0)),
                std::numeric_limits<int32_t>::max());
      return ge::GRAPH_FAILED;
    }
    conv_slots64 = conv_state.GetDim(0);
    conv_len64   = conv_state.GetDim(1);
    ssm_slots64  = ssm_cache.GetDim(0);
  }
  const int64_t checkpoint_stride64 = conv_len64 - 2;
  if (checkpoint_stride64 <= 0 || checkpoint_stride64 > std::numeric_limits<uint32_t>::max()) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] invalid checkpoint_stride=(conv_len - 2)=%lld (must be in [1, %u])",
              static_cast<long long>(checkpoint_stride64),
              static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
    return ge::GRAPH_FAILED;
  }
  if (!CheckInputShape(context, "a", context->GetInputShape(A_INDEX), {tokens64, heads64}) ||
      !CheckInputShape(context, "z", context->GetInputShape(Z_INDEX),
                       {tokens64, heads64, static_cast<int64_t>(kHeadDim)}) ||
      !CheckInputShape(context, "conv_weight", context->GetInputShape(CONV_WEIGHT_INDEX),
                       {4, conv_dim64}) ||
      !CheckInputShape(context, "a_log", context->GetInputShape(A_LOG_INDEX), {heads64}) ||
      !CheckInputShape(context, "dt_bias", context->GetInputShape(DT_BIAS_INDEX), {heads64}) ||
      !CheckInputShape(context, "conv_state_read_indices",
                       context->GetInputShape(CONV_STATE_READ_INDICES_INDEX),
                       {batch_size64}) ||
      !CheckInputShape(context, "conv_state_write_indices",
                       context->GetInputShape(CONV_STATE_WRITE_INDICES_INDEX),
                       {batch_size64}) ||
      !CheckInputShape(context, "ssm_state_read_indices",
                       context->GetInputShape(SSM_STATE_READ_INDICES_INDEX),
                       {batch_size64}) ||
      !CheckInputShape(context, "ssm_state_write_indices",
                       context->GetInputShape(SSM_STATE_WRITE_INDICES_INDEX),
                       {batch_size64}) ||
      (!paged_bank &&
       !CheckInputShape(context, "ssm_cache", ssm_cache_storage,
                        {-1,
                         heads64,
                         static_cast<int64_t>(kHeadDim),
                         static_cast<int64_t>(kHeadDim)})) ||
      !CheckInputShape(context, "mask_lower", context->GetInputShape(MASK_LOWER_INDEX),
                       {static_cast<int64_t>(kChunkSize),
                        static_cast<int64_t>(kChunkSize)}) ||
      !CheckInputShape(context, "mask_full", context->GetInputShape(MASK_FULL_INDEX),
                       {static_cast<int64_t>(kChunkSize),
                        static_cast<int64_t>(kChunkSize)}) ||
      !CheckInputShape(context, "minus_identity", context->GetInputShape(MINUS_IDENTITY_INDEX),
                       {static_cast<int64_t>(kChunkSize),
                        static_cast<int64_t>(kChunkSize)}) ||
      !CheckInputShape(context, "cu_seqlens", cu_seqlens_storage, {batch_size64 + 1}) ||
      !CheckInputShape(context, "norm_weight", context->GetInputShape(NORM_WEIGHT_INDEX),
                       {static_cast<int64_t>(kHeadDim)})) {
    return ge::GRAPH_FAILED;
  }

  const ConvChannelTiling conv_channel_tiling =
      ResolveConvChannelTiling(conv_dim, arch_policy, vector_task_count);
  const uint32_t base_dim = conv_channel_tiling.base_dim;
  const uint32_t base_dim_count = conv_channel_tiling.base_dim_count;
  const uint32_t token_core_budget =
      std::max<uint32_t>(vector_task_count / base_dim_count, 1);
  const uint32_t token_block_size = CeilDiv(tokens, token_core_budget);
  const uint32_t token_block_count = CeilDiv(tokens, token_block_size);
  uint64_t ffts_addr = 0;
  const auto* attrs = attrs_pre;
  if (attrs == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] context->GetAttrs() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const int64_t* ffts_addr_ptr = attrs->GetAttrPointer<int64_t>(0);
  if (ffts_addr_ptr == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] required attr[0] 'ffts_addr' is nullptr");
    return ge::GRAPH_FAILED;
  }
  const int64_t* num_matrices_ptr = attrs->GetAttrPointer<int64_t>(1);
  if (num_matrices_ptr == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] required attr[1] 'num_matrices' is nullptr");
    return ge::GRAPH_FAILED;
  }
  ffts_addr = static_cast<uint64_t>(*ffts_addr_ptr);
  const int64_t num_matrices64 = *num_matrices_ptr;
  const uint64_t max_non_empty_seqs =
      std::min<uint64_t>(static_cast<uint64_t>(batch_size),
                         static_cast<uint64_t>(tokens));
  const uint64_t max_chunks =
      max_non_empty_seqs +
      (static_cast<uint64_t>(tokens) - max_non_empty_seqs) / kChunkSize;
  const uint64_t eff_bsnd_tokens =
      (batch_size == 1 && static_cast<uint64_t>(tokens) > kA2A3StreamWindowTokens)
          ? kA2A3StreamWindowTokens
          : static_cast<uint64_t>(tokens);
  if (num_matrices64 <= 0 ||
      num_matrices64 >
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] attr 'num_matrices'=%lld out of range [1, %u]",
              static_cast<long long>(num_matrices64),
              static_cast<unsigned int>(std::numeric_limits<uint32_t>::max()));
    return ge::GRAPH_FAILED;
  }
  if (num_matrices64 % heads64 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] attr 'num_matrices'=%lld must be divisible by num_heads=%lld",
              static_cast<long long>(num_matrices64),
              static_cast<long long>(heads64));
    return ge::GRAPH_FAILED;
  }
  if (static_cast<uint64_t>(num_matrices64) >
      max_chunks * static_cast<uint64_t>(heads64)) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] attr 'num_matrices'=%lld exceeds max_chunks(%llu) * num_heads(%lld) = %llu (batch_size=%u, tokens=%u, chunk_size=%llu)",
              static_cast<long long>(num_matrices64),
              static_cast<unsigned long long>(max_chunks),
              static_cast<long long>(heads64),
              static_cast<unsigned long long>(max_chunks * static_cast<uint64_t>(heads64)),
              static_cast<unsigned int>(batch_size),
              static_cast<unsigned int>(tokens),
              static_cast<unsigned long long>(kChunkSize));
    return ge::GRAPH_FAILED;
  }
  if (eff_bsnd_tokens * static_cast<uint64_t>(heads) * kChunkSize >
      std::numeric_limits<uint32_t>::max()) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] eff_tokens(%llu) * num_heads(%u) * chunk_size(%llu) = %llu exceeds uint32_max",
              static_cast<unsigned long long>(eff_bsnd_tokens),
              static_cast<unsigned int>(heads),
              static_cast<unsigned long long>(kChunkSize),
              static_cast<unsigned long long>(eff_bsnd_tokens * static_cast<uint64_t>(heads) * kChunkSize));
    return ge::GRAPH_FAILED;
  }
  const uint32_t num_matrices = static_cast<uint32_t>(num_matrices64);

  MegaGdnPrefillOpTilingData tiling;
  tiling.set_block_dim(block_dim);
  tiling.set_vector_task_count(vector_task_count);
  tiling.set_target_arch(static_cast<uint32_t>(arch_policy.target));
  tiling.set_num_matrices(num_matrices);
  tiling.set_batch_size(batch_size);
  tiling.set_num_heads(heads);
  tiling.set_num_key_heads(key_heads);
  tiling.set_token_block_size(token_block_size);
  tiling.set_token_block_count(token_block_count);
  tiling.set_base_dim(base_dim);
  tiling.set_base_dim_count(base_dim_count);
  tiling.set_conv_dim(conv_dim);
  tiling.set_conv_state_slots(static_cast<uint32_t>(conv_slots64));
  tiling.set_conv_state_len(static_cast<uint32_t>(conv_len64));
  tiling.set_ssm_state_slots(static_cast<uint32_t>(ssm_slots64));
  tiling.set_checkpoint_stride(static_cast<uint32_t>(checkpoint_stride64));
  tiling.set_total_tokens(tokens);
  tiling.set_ffts_addr(ffts_addr);
  tiling.set_conv_slot_stride(conv_slot_stride_attr);
  tiling.set_ssm_slot_stride(ssm_slot_stride_attr);
  tiling.set_global_null(global_null_attr ? 1u : 0u);

  const auto* ssm_cache_desc = context->GetInputDesc(SSM_CACHE_INDEX);
  const auto* ssm_cache_out_desc = context->GetOutputDesc(2);
  if (ssm_cache_desc == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] input 'ssm_cache' (index 12) desc is nullptr");
    return ge::GRAPH_FAILED;
  }
  const ge::DataType ssm_cache_dtype = ssm_cache_desc->GetDataType();
  if (ssm_cache_out_desc != nullptr &&
      ssm_cache_out_desc->GetDataType() != ssm_cache_dtype) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] output 'ssm_cache_out' dtype=%s does not match input 'ssm_cache' dtype=%s",
              DtypeToStr(ssm_cache_out_desc->GetDataType()).c_str(),
              DtypeToStr(ssm_cache_dtype).c_str());
    return ge::GRAPH_FAILED;
  }
  uint64_t state_tiling_key = 100;
  int64_t ssm_elem_bytes = 4;
  if (ssm_cache_dtype == ge::DT_FLOAT) {
    state_tiling_key = 100;
    ssm_elem_bytes = 4;
  } else if (ssm_cache_dtype == ge::DT_FLOAT16) {
    state_tiling_key = 101;
    ssm_elem_bytes = 2;
  } else if (ssm_cache_dtype == ge::DT_BF16) {
    state_tiling_key = 102;
    ssm_elem_bytes = 2;
  } else {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] unsupported 'ssm_cache' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
              DtypeToStr(ssm_cache_dtype).c_str());
    return ge::GRAPH_FAILED;
  }
  if (paged_bank) {
    const int64_t ssm_align_elems = 32 / ssm_elem_bytes;
    if (ssm_slot_stride_attr % ssm_align_elems != 0) {
      OPS_LOG_E(context,
                "[MegaGdnPrefillOp][paged] attr 'ssm_slot_stride'=%lld elems (%lldB/elem for dtype=%s) is not 32B-aligned (must be a multiple of %lld elements)",
                static_cast<long long>(ssm_slot_stride_attr),
                static_cast<long long>(ssm_elem_bytes),
                DtypeToStr(ssm_cache_dtype).c_str(),
                static_cast<long long>(ssm_align_elems));
      return ge::GRAPH_FAILED;
    }
  }
  context->SetTilingKey(state_tiling_key);
  context->SetBlockDim(block_dim);
  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] SetScheduleMode(1) failed");
    return ge::GRAPH_FAILED;
  }
  auto* raw_tiling = context->GetRawTilingData();
  if (raw_tiling == nullptr || raw_tiling->GetData() == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] context->GetRawTilingData() or its buffer is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (raw_tiling->GetCapacity() < tiling.GetDataSize()) {
    OPS_LOG_E(context,
              "[MegaGdnPrefillOp] raw tiling buffer capacity=%llu < required size=%llu",
              static_cast<unsigned long long>(raw_tiling->GetCapacity()),
              static_cast<unsigned long long>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
  raw_tiling->SetDataSize(tiling.GetDataSize());

  size_t* workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes == nullptr) {
    OPS_LOG_E(context, "[MegaGdnPrefillOp] context->GetWorkspaceSizes(1) returned nullptr");
    return ge::GRAPH_FAILED;
  }
  const uint64_t user_workspace_bytes =
      CalcUserWorkspaceBytes(block_dim,
                             num_matrices,
                             batch_size,
                             tokens,
                             heads,
                             conv_dim,
                             static_cast<uint32_t>(conv_len64));
  workspace_sizes[0] = user_workspace_bytes + platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

struct MegaGdnPrefillOpCompileInfo {};

static ge::graphStatus TilingParse(gert::TilingParseContext* context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnPrefillOp)
    .Tiling(TilingFunc)
    .TilingParse<MegaGdnPrefillOpCompileInfo>(TilingParse);
}  // namespace optiling
