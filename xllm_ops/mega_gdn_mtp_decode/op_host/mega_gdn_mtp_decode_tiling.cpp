#include "mega_gdn_mtp_decode_tiling.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// This implementation include depends on the complete CANN host declarations.
#include "mega_gdn_mtp_decode_tiling_a5.inc"

namespace optiling {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMinSequenceLength = 2;
constexpr int64_t kMaxSequenceLength = 17;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

// Multi-concurrency kernel templates:
//   104 / 114 : FUSED_QK_GRP_S4  (AIV_ONLY, zero-sync, upfront multi-group Conv+Norm+Gates, static S=4)
//   100 / 110 : FUSED_QK_GRP_DYN (AIV_ONLY, zero-sync, dynamic S in [2,17], Fla / NonFla)
//   204 / 214 : HEAD_BALANCED_S4 (MIX_AIV_1_0, 1-shot SyncAll, per-V-head balanced, static S=4)
//   200 / 210 : HEAD_BALANCED_DYN(MIX_AIV_1_0, 1-shot SyncAll, per-V-head balanced + splitIndices)
constexpr uint64_t kKeyFusedS4Fla     = 104;
constexpr uint64_t kKeyFusedS4NonFla  = 114;
constexpr uint64_t kKeyFusedDynFla    = 100;
constexpr uint64_t kKeyFusedDynNonFla = 110;
constexpr uint64_t kKeyBalS4Fla       = 204;
constexpr uint64_t kKeyBalS4NonFla    = 214;
constexpr uint64_t kKeyBalDynFla      = 200;
constexpr uint64_t kKeyBalDynNonFla   = 210;
constexpr uint64_t kKeyPagedFusedQ8Fla   = 30108;
constexpr uint64_t kKeyPagedFusedDynFla  = 30100;
constexpr uint64_t kKeyPagedBalQ8Fla     = 30208;
constexpr uint64_t kKeyPagedBalDynFla    = 30200;
constexpr size_t kConvSlotStrideAttr = 1;
constexpr size_t kSsmSlotStrideAttr  = 2;
constexpr size_t kGlobalNullAttr     = 3;
constexpr size_t kPagedSsmModeAttr   = 4;
constexpr size_t kQueryCapAttr       = 5;
constexpr size_t kStateSlotsAttr     = 6;

enum InputIndex : size_t {
  kQkv = 0,
  kZ = 1,
  kB = 2,
  kA = 3,
  kConvWeight = 4,
  kConvState = 5,
  kALog = 6,
  kDtBias = 7,
  kSsmState = 8,
  kReadStateIndices = 9,
  kWriteStateIndices = 10,
  kNumAcceptedTokens = 11,
  kNormWeight = 12,
};

struct ShapeInfo {
  int64_t batch_size = 0;
  int64_t sequence_length = 0;
  int64_t conv_state_length = 0;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  int64_t state_index_width = 1;
};

bool IsSupportedHeadGeometry(int64_t num_k_heads, int64_t num_v_heads) {
  if (num_k_heads < 1 || num_k_heads > 16 ||
      (num_k_heads & (num_k_heads - 1)) != 0 ||
      num_v_heads % num_k_heads != 0) {
    return false;
  }
  const int64_t v_heads_per_k = num_v_heads / num_k_heads;
  return v_heads_per_k >= 1 && v_heads_per_k <= 4;
}

bool HasShape(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) {
    return false;
  }
  size_t index = 0;
  for (const int64_t dim : dims) {
    if (shape.GetDim(index++) != dim) {
      return false;
    }
  }
  return true;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context, ShapeInfo& info) {
  constexpr std::array<size_t, 13> kRequiredInputs = {
      kQkv, kZ, kB, kA, kConvWeight, kConvState, kALog, kDtBias,
      kSsmState, kReadStateIndices, kWriteStateIndices, kNumAcceptedTokens, kNormWeight};
  for (const size_t index : kRequiredInputs) {
    if (context->GetInputShape(index) == nullptr ||
        context->GetInputDesc(index) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }

  const gert::Shape& qkv = context->GetInputShape(kQkv)->GetStorageShape();
  const gert::Shape& z = context->GetInputShape(kZ)->GetStorageShape();
  const gert::Shape& b = context->GetInputShape(kB)->GetStorageShape();
  const gert::Shape& a = context->GetInputShape(kA)->GetStorageShape();
  const gert::Shape& conv_weight = context->GetInputShape(kConvWeight)->GetStorageShape();
  const gert::Shape& conv_state = context->GetInputShape(kConvState)->GetStorageShape();
  const gert::Shape& a_log = context->GetInputShape(kALog)->GetStorageShape();
  const gert::Shape& dt_bias = context->GetInputShape(kDtBias)->GetStorageShape();
  const gert::Shape& ssm_state = context->GetInputShape(kSsmState)->GetStorageShape();
  const gert::Shape& read_indices = context->GetInputShape(kReadStateIndices)->GetStorageShape();
  const gert::Shape& write_indices = context->GetInputShape(kWriteStateIndices)->GetStorageShape();
  const gert::Shape& accepted = context->GetInputShape(kNumAcceptedTokens)->GetStorageShape();
  const gert::Shape& norm_weight = context->GetInputShape(kNormWeight)->GetStorageShape();

  if (qkv.GetDimNum() != 3 || z.GetDimNum() != 4 || b.GetDimNum() != 3 ||
      a.GetDimNum() != 3 || conv_weight.GetDimNum() != 2 ||
      conv_state.GetDimNum() != 3 || a_log.GetDimNum() != 1 ||
      dt_bias.GetDimNum() != 1 || ssm_state.GetDimNum() != 4 ||
      accepted.GetDimNum() != 1 || norm_weight.GetDimNum() != 1) {
    return ge::GRAPH_FAILED;
  }

  info.batch_size = qkv.GetDim(0);
  info.state_index_width = read_indices.GetDimNum() == 2 ? 2 : 1;
  const bool split_indices = info.state_index_width == 2;
  const bool valid_indices =
      split_indices ? HasShape(read_indices, {info.batch_size, 2}) &&
                          HasShape(write_indices, {info.batch_size, 2})
                    : HasShape(read_indices, {info.batch_size}) &&
                          HasShape(write_indices, {info.batch_size});
  info.sequence_length = qkv.GetDim(1);
  const int64_t conv_dim = qkv.GetDim(2);
  info.conv_state_length = info.sequence_length + 2;
  info.num_v_heads = z.GetDim(2);
  const int64_t qk_width = conv_dim - info.num_v_heads * kHeadDim;

  if (info.batch_size < 1 || info.batch_size > kMaxBatchSize ||
      info.sequence_length < kMinSequenceLength ||
      info.sequence_length > kMaxSequenceLength || conv_dim <= 0 ||
      conv_dim % kHeadDim != 0 || qk_width <= 0 ||
      qk_width % (2 * kHeadDim) != 0 ||
      !HasShape(z, {info.batch_size, info.sequence_length, info.num_v_heads, kHeadDim}) ||
      !HasShape(b, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !HasShape(a, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !HasShape(conv_weight, {4, conv_dim}) || conv_state.GetDim(0) < 1 ||
      (!split_indices && conv_state.GetDim(0) > kMaxNumCacheSlots) ||
      !HasShape(conv_state, {conv_state.GetDim(0), info.conv_state_length, conv_dim}) ||
      !HasShape(a_log, {info.num_v_heads}) ||
      !HasShape(dt_bias, {info.num_v_heads}) ||
      !HasShape(ssm_state,
                {split_indices ? ssm_state.GetDim(0)
                               : conv_state.GetDim(0) * info.sequence_length,
                 info.num_v_heads, kHeadDim, kHeadDim}) ||
      !valid_indices || ssm_state.GetDim(0) < 1 ||
      !HasShape(accepted, {info.batch_size}) ||
      !HasShape(norm_weight, {kHeadDim})) {
    return ge::GRAPH_FAILED;
  }

  info.num_k_heads = qk_width / (2 * kHeadDim);
  if (!IsSupportedHeadGeometry(info.num_k_heads, info.num_v_heads)) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus MegaGdnMtpDecodeTiling(gert::TilingContext* context) {
  if (platform_ascendc::PlatformAscendC(context->GetPlatformInfo())
          .GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
    return gdn_a5_backend::optiling::MegaGdnMtpDecodeTiling(context);
  }

  const auto* attrs_early = context->GetAttrs();
  const bool* paged_ptr = (attrs_early == nullptr) ? nullptr : attrs_early->GetAttrPointer<bool>(kPagedSsmModeAttr);
  const bool paged_mode = (paged_ptr != nullptr && *paged_ptr);
  if (paged_mode) {
    const auto* conv_stride_ptr = attrs_early->GetAttrPointer<int64_t>(kConvSlotStrideAttr);
    const auto* ssm_stride_ptr  = attrs_early->GetAttrPointer<int64_t>(kSsmSlotStrideAttr);
    const auto* global_null_ptr = attrs_early->GetAttrPointer<bool>(kGlobalNullAttr);
    const auto* query_cap_ptr   = attrs_early->GetAttrPointer<int64_t>(kQueryCapAttr);
    const auto* state_slots_ptr = attrs_early->GetAttrPointer<int64_t>(kStateSlotsAttr);
    const auto* fla_p           = attrs_early->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
    if (!conv_stride_ptr || !ssm_stride_ptr || !global_null_ptr || !query_cap_ptr || !state_slots_ptr || !fla_p || !(*fla_p)) {
      return ge::GRAPH_FAILED;
    }
    const gert::Shape& qkv = context->GetInputShape(kQkv)->GetStorageShape();
    const gert::Shape& z   = context->GetInputShape(kZ)->GetStorageShape();
    const gert::Shape& b   = context->GetInputShape(kB)->GetStorageShape();
    const gert::Shape& a   = context->GetInputShape(kA)->GetStorageShape();
    const gert::Shape& cw  = context->GetInputShape(kConvWeight)->GetStorageShape();
    const gert::Shape& cs  = context->GetInputShape(kConvState)->GetStorageShape();
    const gert::Shape& al  = context->GetInputShape(kALog)->GetStorageShape();
    const gert::Shape& dt  = context->GetInputShape(kDtBias)->GetStorageShape();
    const gert::Shape& ss  = context->GetInputShape(kSsmState)->GetStorageShape();
    const gert::Shape& pg  = context->GetInputShape(kReadStateIndices)->GetStorageShape();
    const gert::Shape& st  = context->GetInputShape(kWriteStateIndices)->GetStorageShape();
    const gert::Shape& ac  = context->GetInputShape(kNumAcceptedTokens)->GetStorageShape();
    const gert::Shape& nw  = context->GetInputShape(kNormWeight)->GetStorageShape();
    if (qkv.GetDimNum() != 2 || z.GetDimNum() != 3 || b.GetDimNum() != 2 || a.GetDimNum() != 2 ||
        cw.GetDimNum() != 2 || cs.GetDimNum() != 1 || al.GetDimNum() != 1 || dt.GetDimNum() != 1 ||
        ss.GetDimNum() != 1 || pg.GetDimNum() != 2 || st.GetDimNum() != 1 ||
        ac.GetDimNum() != 1 || nw.GetDimNum() != 1) {
      return ge::GRAPH_FAILED;
    }
    const int64_t max_tokens = qkv.GetDim(0);
    const int64_t conv_dim   = qkv.GetDim(1);
    const int64_t nv         = z.GetDim(1);
    const int64_t qk_width   = conv_dim - nv * kHeadDim;
    const int64_t nk         = qk_width / (2 * kHeadDim);
    const int64_t batch_sz   = pg.GetDim(0);
    const int64_t q_cap      = pg.GetDim(1);
    const int64_t st_slots   = *state_slots_ptr;
    const int64_t cs_stride  = *conv_stride_ptr;
    const int64_t ss_stride  = *ssm_stride_ptr;
    if (max_tokens < 1 || batch_sz < 1 || batch_sz > 64 || q_cap < 1 || q_cap > kMaxSequenceLength ||
        q_cap != *query_cap_ptr || st_slots < 1 ||
        conv_dim <= 0 || conv_dim % kHeadDim != 0 || qk_width <= 0 || qk_width % (2 * kHeadDim) != 0 ||
        !IsSupportedHeadGeometry(nk, nv) ||
        !HasShape(z, {max_tokens, nv, kHeadDim}) || !HasShape(b, {max_tokens, nv}) || !HasShape(a, {max_tokens, nv}) ||
        !HasShape(cw, {4, conv_dim}) || !HasShape(al, {nv}) || !HasShape(dt, {nv}) ||
        !HasShape(st, {batch_sz + 1}) || !HasShape(ac, {batch_sz}) ||
        !HasShape(nw, {kHeadDim}) ||
        cs_stride < (q_cap + 2) * conv_dim || ss_stride < nv * kHeadDim * kHeadDim ||
        cs.GetDim(0) < (st_slots - 1) * cs_stride + (q_cap + 2) * conv_dim ||
        ss.GetDim(0) < (st_slots - 1) * ss_stride + nv * kHeadDim * kHeadDim) {
      return ge::GRAPH_FAILED;
    }
    const ge::DataType paged_ssm_dtype = context->GetInputDesc(kSsmState)->GetDataType();
    const auto* paged_ssm_out_desc = context->GetOutputDesc(2);
    if (paged_ssm_out_desc != nullptr &&
        paged_ssm_out_desc->GetDataType() != paged_ssm_dtype) {
      return ge::GRAPH_FAILED;
    }
    uint64_t paged_state_key_offset = 0;
    int64_t paged_ssm_elem_bytes = 4;
    if (paged_ssm_dtype == ge::DT_FLOAT) {
      paged_state_key_offset = 0;
      paged_ssm_elem_bytes = 4;
    } else if (paged_ssm_dtype == ge::DT_FLOAT16) {
      paged_state_key_offset = 10000;
      paged_ssm_elem_bytes = 2;
    } else if (paged_ssm_dtype == ge::DT_BF16) {
      paged_state_key_offset = 20000;
      paged_ssm_elem_bytes = 2;
    } else {
      return ge::GRAPH_FAILED;
    }
    if ((cs_stride * 2) % 32 != 0 || (ss_stride * paged_ssm_elem_bytes) % 32 != 0) {
      return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aiv_cores   = platform.GetCoreNumAiv();
    if (aiv_cores == 0) {
      return ge::GRAPH_FAILED;
    }
    const uint32_t qk_groups   = static_cast<uint32_t>(batch_sz * nk);
    const uint32_t total_heads = static_cast<uint32_t>(batch_sz * nv);
    const uint32_t ratio       = static_cast<uint32_t>(nv / nk);
    const uint32_t grp_cap     = std::min(qk_groups, aiv_cores);
    const uint32_t max_grps    = (qk_groups + grp_cap - 1) / grp_cap;
    const uint32_t grp_blocks  = (qk_groups % max_grps == 0) ? (qk_groups / max_grps) : grp_cap;
    const uint32_t max_h_grp   = max_grps * ratio;
    const uint32_t bal_blocks  = std::min(total_heads, aiv_cores);
    const uint32_t max_h_bal   = (total_heads + bal_blocks - 1) / bal_blocks;
    const bool can_fused_ub    = (q_cap * 1024 + ratio * q_cap * 256 <= 23680);
    const bool use_balanced    = (!can_fused_ub) || (q_cap >= 2 && max_h_bal < max_h_grp);
    uint64_t tkey = 0;
    uint32_t bdim = 0;
    if (use_balanced) {
      tkey = (q_cap == 8) ? kKeyPagedBalQ8Fla : kKeyPagedBalDynFla;
      bdim = bal_blocks;
    } else {
      tkey = (q_cap == 8) ? kKeyPagedFusedQ8Fla : kKeyPagedFusedDynFla;
      bdim = grp_blocks;
    }
    MegaGdnMtpDecodeTilingData tiling;
    tiling.set_batch_size(batch_sz);
    tiling.set_sequence_length(q_cap);
    tiling.set_num_k_heads(nk);
    tiling.set_num_v_heads(nv);
    tiling.set_state_index_width(q_cap);
    tiling.set_conv_slot_stride(cs_stride);
    tiling.set_ssm_slot_stride(ss_stride);
    tiling.set_state_slots(st_slots);
    tiling.set_global_null(*global_null_ptr ? 1 : 0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(paged_state_key_offset + tkey);
    context->SetBlockDim(bdim);
    if (use_balanced) {
      if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
      }
    }
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
  }

  ShapeInfo info;
  if (GetShapeInfo(context, info) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = context->GetAttrs();
  const bool* fla_ptr = attrs == nullptr ? nullptr
                                         : attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (fla_ptr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool is_fla = *fla_ptr;

  const ge::DataType ssm_dtype = context->GetInputDesc(kSsmState)->GetDataType();
  const auto* ssm_out_desc = context->GetOutputDesc(2);
  if (ssm_out_desc != nullptr && ssm_out_desc->GetDataType() != ssm_dtype) {
    return ge::GRAPH_FAILED;
  }
  uint64_t state_key_offset = 0;
  if (ssm_dtype == ge::DT_FLOAT) {
    state_key_offset = 0;
  } else if (ssm_dtype == ge::DT_FLOAT16) {
    state_key_offset = 10000;
  } else if (ssm_dtype == ge::DT_BF16) {
    state_key_offset = 20000;
  } else {
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t aiv_cores = platform.GetCoreNumAiv();
  if (aiv_cores == 0) {
    return ge::GRAPH_FAILED;
  }
  const uint32_t qk_groups = static_cast<uint32_t>(info.batch_size * info.num_k_heads);
  const uint32_t total_heads = static_cast<uint32_t>(info.batch_size * info.num_v_heads);
  const uint32_t ratio = static_cast<uint32_t>(info.num_v_heads / info.num_k_heads);

  const uint32_t grp_cap = std::min(qk_groups, aiv_cores);
  const uint32_t max_grps = (qk_groups + grp_cap - 1) / grp_cap;
  // Tighten active cores when qk_groups divides evenly by max_grps (e.g., 64/2=32
  // on 48 or 40 AIV) so all active cores do uniform work with less contention.
  const uint32_t grp_blocks =
      (qk_groups % max_grps == 0) ? (qk_groups / max_grps) : grp_cap;
  const uint32_t max_heads_grp = max_grps * ratio;

  const uint32_t bal_blocks = std::min(total_heads, aiv_cores);
  const uint32_t max_heads_bal = (total_heads + bal_blocks - 1) / bal_blocks;

  const bool split_indices = (info.state_index_width == 2);
  // In FP32, when 0-SyncAll distributes qk_groups evenly across >= 32 active
  // cores (high HBM saturation, e.g. B=8 -> 32c on 48-AIV), saving just 1 head
  // via V-head balancing is offset by SyncAll + convOut GM roundtrip.
  const bool fp32_even_grp_prefers_nosync =
      (state_key_offset == 0) && (grp_blocks < grp_cap) && (grp_blocks >= 32) &&
      (max_heads_bal + 1 == max_heads_grp) && (max_heads_grp >= 4) && (max_heads_grp <= 6);
  const bool use_head_balanced =
      split_indices ||
      ((max_heads_bal < max_heads_grp) && !fp32_even_grp_prefers_nosync);
  const bool is_s4 = (info.sequence_length == 4);

  uint64_t tiling_key = 0;
  uint32_t block_dim = 0;
  if (use_head_balanced) {
    if (is_s4 && !split_indices) {
      tiling_key = is_fla ? kKeyBalS4Fla : kKeyBalS4NonFla;
    } else {
      tiling_key = is_fla ? kKeyBalDynFla : kKeyBalDynNonFla;
    }
    block_dim = bal_blocks;
  } else {
    if (is_s4) {
      tiling_key = is_fla ? kKeyFusedS4Fla : kKeyFusedS4NonFla;
    } else {
      tiling_key = is_fla ? kKeyFusedDynFla : kKeyFusedDynNonFla;
    }
    block_dim = grp_blocks;
  }

  if (block_dim == 0) {
    return ge::GRAPH_FAILED;
  }

  MegaGdnMtpDecodeTilingData tiling;
  tiling.set_batch_size(info.batch_size);
  tiling.set_sequence_length(info.sequence_length);
  tiling.set_num_k_heads(info.num_k_heads);
  tiling.set_num_v_heads(info.num_v_heads);
  tiling.set_conv_slot_stride(0);
  tiling.set_ssm_slot_stride(0);
  tiling.set_state_slots(0);
  tiling.set_global_null(0);
  tiling.set_state_index_width(info.state_index_width);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  context->SetTilingKey(state_key_offset + tiling_key);
  context->SetBlockDim(block_dim);
  if (use_head_balanced) {
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }

  size_t* workspace_sizes = context->GetWorkspaceSizes(1);
  workspace_sizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnMtpDecode).Tiling(MegaGdnMtpDecodeTiling);

}  // namespace optiling
