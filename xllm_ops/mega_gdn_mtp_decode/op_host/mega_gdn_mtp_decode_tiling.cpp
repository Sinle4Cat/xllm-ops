#include "mega_gdn_mtp_decode_tiling.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <sstream>
#include <string>

#include "log/ops_log.h"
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
  ge::DataType ssm_dtype = ge::DT_UNDEFINED;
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

const char* InputName(size_t index) {
  switch (index) {
    case kQkv: return "qkv";
    case kZ: return "z";
    case kB: return "b";
    case kA: return "a";
    case kConvWeight: return "convWeight";
    case kConvState: return "convState";
    case kALog: return "aLog";
    case kDtBias: return "dtBias";
    case kSsmState: return "ssmState";
    case kReadStateIndices: return "readStateIndices";
    case kWriteStateIndices: return "writeStateIndices";
    case kNumAcceptedTokens: return "numAcceptedTokens";
    case kNormWeight: return "normWeight";
    default: return "unknown";
  }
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
    oss << d;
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

bool CheckRank(gert::TilingContext* context,
               const char* tag,
               const char* name,
               const gert::Shape& shape,
               size_t expected_rank,
               const char* layout_hint) {
  if (__builtin_expect(shape.GetDimNum() != expected_rank, 0)) {
    OPS_LOG_E(context,
              "%s input '%s' rank must be %zu (%s), got %zu with shape %s",
              tag, name, expected_rank, layout_hint, shape.GetDimNum(),
              ShapeToStr(shape).c_str());
    return false;
  }
  return true;
}

bool CheckShape(gert::TilingContext* context,
                const char* tag,
                const char* name,
                const gert::Shape& shape,
                std::initializer_list<int64_t> expected) {
  if (__builtin_expect(!HasShape(shape, expected), 0)) {
    OPS_LOG_E(context,
              "%s input '%s' shape mismatch: got %s, expected %s",
              tag, name, ShapeToStr(shape).c_str(),
              ExpectedDimsToStr(expected).c_str());
    return false;
  }
  return true;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context, ShapeInfo& info) {
  constexpr std::array<size_t, 13> kRequiredInputs = {
      kQkv, kZ, kB, kA, kConvWeight, kConvState, kALog, kDtBias,
      kSsmState, kReadStateIndices, kWriteStateIndices, kNumAcceptedTokens, kNormWeight};
  std::array<const gert::StorageShape*, 13> input_shapes{};
  for (const size_t index : kRequiredInputs) {
    input_shapes[index] = context->GetInputShape(index);
    if (input_shapes[index] == nullptr) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] input '%s' (index %zu) shape is nullptr",
                InputName(index), index);
      return ge::GRAPH_FAILED;
    }
    const auto* input_desc = context->GetInputDesc(index);
    if (input_desc == nullptr) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] input '%s' (index %zu) desc is nullptr",
                InputName(index), index);
      return ge::GRAPH_FAILED;
    }
    if (index == kSsmState) {
      info.ssm_dtype = input_desc->GetDataType();
    }
  }

  const gert::Shape& qkv = input_shapes[kQkv]->GetStorageShape();
  const gert::Shape& z = input_shapes[kZ]->GetStorageShape();
  const gert::Shape& b = input_shapes[kB]->GetStorageShape();
  const gert::Shape& a = input_shapes[kA]->GetStorageShape();
  const gert::Shape& conv_weight = input_shapes[kConvWeight]->GetStorageShape();
  const gert::Shape& conv_state = input_shapes[kConvState]->GetStorageShape();
  const gert::Shape& a_log = input_shapes[kALog]->GetStorageShape();
  const gert::Shape& dt_bias = input_shapes[kDtBias]->GetStorageShape();
  const gert::Shape& ssm_state = input_shapes[kSsmState]->GetStorageShape();
  const gert::Shape& read_indices = input_shapes[kReadStateIndices]->GetStorageShape();
  const gert::Shape& write_indices = input_shapes[kWriteStateIndices]->GetStorageShape();
  const gert::Shape& accepted = input_shapes[kNumAcceptedTokens]->GetStorageShape();
  const gert::Shape& norm_weight = input_shapes[kNormWeight]->GetStorageShape();

  if (!CheckRank(context, "[MegaGdnMtpDecode]", "qkv", qkv, 3, "[B, S, convDim]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "z", z, 4, "[B, S, NV, 128]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "b", b, 3, "[B, S, NV]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "a", a, 3, "[B, S, NV]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "convWeight", conv_weight, 2, "[4, convDim]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "convState", conv_state, 3, "[conv_slots, S+2, convDim]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "aLog", a_log, 1, "[NV]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "dtBias", dt_bias, 1, "[NV]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "ssmState", ssm_state, 4, "[ssm_slots, NV, 128, 128]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "numAcceptedTokens", accepted, 1, "[B]") ||
      !CheckRank(context, "[MegaGdnMtpDecode]", "normWeight", norm_weight, 1, "[128]")) {
    return ge::GRAPH_FAILED;
  }

  info.batch_size = qkv.GetDim(0);
  if (info.batch_size < 1 || info.batch_size > kMaxBatchSize) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] invalid batch_size=%lld from qkv%s (must be in [1, %lld])",
              static_cast<long long>(info.batch_size), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kMaxBatchSize));
    return ge::GRAPH_FAILED;
  }
  info.sequence_length = qkv.GetDim(1);
  if (info.sequence_length < kMinSequenceLength ||
      info.sequence_length > kMaxSequenceLength) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] invalid sequence_length=%lld from qkv%s (must be in [%lld, %lld])",
              static_cast<long long>(info.sequence_length), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kMinSequenceLength),
              static_cast<long long>(kMaxSequenceLength));
    return ge::GRAPH_FAILED;
  }
  info.state_index_width = read_indices.GetDimNum() == 2 ? 2 : 1;
  const bool split_indices = info.state_index_width == 2;
  const bool valid_indices =
      split_indices ? HasShape(read_indices, {info.batch_size, 2}) &&
                          HasShape(write_indices, {info.batch_size, 2})
                    : HasShape(read_indices, {info.batch_size}) &&
                          HasShape(write_indices, {info.batch_size});
  if (!valid_indices) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] state indices shape mismatch: readStateIndices=%s, writeStateIndices=%s (expected both [%lld] or both [%lld, 2])",
              ShapeToStr(read_indices).c_str(),
              ShapeToStr(write_indices).c_str(),
              static_cast<long long>(info.batch_size),
              static_cast<long long>(info.batch_size));
    return ge::GRAPH_FAILED;
  }
  const int64_t conv_dim = qkv.GetDim(2);
  if (conv_dim <= 0 || conv_dim % kHeadDim != 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] invalid conv_dim=%lld from qkv%s (must be > 0 and divisible by head_dim=%lld)",
              static_cast<long long>(conv_dim), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  info.conv_state_length = info.sequence_length + 2;
  info.num_v_heads = z.GetDim(2);
  const int64_t conv_heads = conv_dim / kHeadDim;
  if (info.num_v_heads <= 0 || info.num_v_heads >= conv_heads) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] invalid num_v_heads=%lld from z%s for conv_dim=%lld (conv_dim/head_dim=%lld, require 0 < num_v_heads < conv_dim/head_dim)",
              static_cast<long long>(info.num_v_heads), ShapeToStr(z).c_str(),
              static_cast<long long>(conv_dim), static_cast<long long>(conv_heads));
    return ge::GRAPH_FAILED;
  }
  const int64_t qk_head_axes = conv_heads - info.num_v_heads;
  if (qk_head_axes <= 0 || qk_head_axes % 2 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] invalid Q/K head width: conv_dim=%lld, num_v_heads=%lld -> qk_head_axes=(conv_dim/%lld - nv)=%lld (must be > 0 and even)",
              static_cast<long long>(conv_dim), static_cast<long long>(info.num_v_heads),
              static_cast<long long>(kHeadDim), static_cast<long long>(qk_head_axes));
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "[MegaGdnMtpDecode]", "z", z,
                  {info.batch_size, info.sequence_length, info.num_v_heads, kHeadDim}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "b", b,
                  {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "a", a,
                  {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "convWeight", conv_weight, {4, conv_dim})) {
    return ge::GRAPH_FAILED;
  }
  if (conv_state.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] input 'convState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(conv_state.GetDim(0)), ShapeToStr(conv_state).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!split_indices && conv_state.GetDim(0) > kMaxNumCacheSlots) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] input 'convState' dim[0] (slots)=%lld exceeds max=%lld when split_indices=0",
              static_cast<long long>(conv_state.GetDim(0)),
              static_cast<long long>(kMaxNumCacheSlots));
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "[MegaGdnMtpDecode]", "convState", conv_state,
                  {conv_state.GetDim(0), info.conv_state_length, conv_dim}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "aLog", a_log, {info.num_v_heads}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "dtBias", dt_bias, {info.num_v_heads})) {
    return ge::GRAPH_FAILED;
  }
  if (ssm_state.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] input 'ssmState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(ssm_state.GetDim(0)), ShapeToStr(ssm_state).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "[MegaGdnMtpDecode]", "ssmState", ssm_state,
                  {split_indices ? ssm_state.GetDim(0)
                                 : conv_state.GetDim(0) * info.sequence_length,
                   info.num_v_heads, kHeadDim, kHeadDim})) {
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "[MegaGdnMtpDecode]", "numAcceptedTokens", accepted, {info.batch_size}) ||
      !CheckShape(context, "[MegaGdnMtpDecode]", "normWeight", norm_weight, {kHeadDim})) {
    return ge::GRAPH_FAILED;
  }

  info.num_k_heads = qk_head_axes / 2;
  if (!IsSupportedHeadGeometry(info.num_k_heads, info.num_v_heads)) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] unsupported head geometry: num_k_heads=%lld, num_v_heads=%lld (require num_k_heads in {1,2,4,8,16}, num_v_heads %% num_k_heads == 0, and 1 <= num_v_heads/num_k_heads <= 4)",
              static_cast<long long>(info.num_k_heads),
              static_cast<long long>(info.num_v_heads));
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus MegaGdnMtpDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto* platform_info = context->GetPlatformInfo();
  if (platform_info == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] context->GetPlatformInfo() is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(platform_info);
  if (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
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
    if (!conv_stride_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] attr[1] 'convSlotStride' is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (!ssm_stride_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] attr[2] 'ssmSlotStride' is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (!global_null_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] attr[3] 'globalNull' is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (!query_cap_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] attr[5] 'queryCap' is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (!state_slots_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] attr[6] 'stateSlots' is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (!fla_p || !(*fla_p)) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] pagedSsmMode=true requires attr[0] 'flaSsmStateLayout'=true (got %s)",
                fla_p ? "false" : "nullptr");
      return ge::GRAPH_FAILED;
    }
    constexpr std::array<size_t, 13> kRequiredPagedInputs = {
        kQkv, kZ, kB, kA, kConvWeight, kConvState, kALog, kDtBias,
        kSsmState, kReadStateIndices, kWriteStateIndices, kNumAcceptedTokens, kNormWeight};
    std::array<const gert::StorageShape*, 13> paged_shapes{};
    for (const size_t index : kRequiredPagedInputs) {
      paged_shapes[index] = context->GetInputShape(index);
      if (paged_shapes[index] == nullptr) {
        OPS_LOG_E(context,
                  "[MegaGdnMtpDecode][paged] input '%s' (index %zu) shape is nullptr",
                  InputName(index), index);
        return ge::GRAPH_FAILED;
      }
    }
    const gert::Shape& qkv = paged_shapes[kQkv]->GetStorageShape();
    const gert::Shape& z   = paged_shapes[kZ]->GetStorageShape();
    const gert::Shape& b   = paged_shapes[kB]->GetStorageShape();
    const gert::Shape& a   = paged_shapes[kA]->GetStorageShape();
    const gert::Shape& cw  = paged_shapes[kConvWeight]->GetStorageShape();
    const gert::Shape& cs  = paged_shapes[kConvState]->GetStorageShape();
    const gert::Shape& al  = paged_shapes[kALog]->GetStorageShape();
    const gert::Shape& dt  = paged_shapes[kDtBias]->GetStorageShape();
    const gert::Shape& ss  = paged_shapes[kSsmState]->GetStorageShape();
    const gert::Shape& pg  = paged_shapes[kReadStateIndices]->GetStorageShape();
    const gert::Shape& st  = paged_shapes[kWriteStateIndices]->GetStorageShape();
    const gert::Shape& ac  = paged_shapes[kNumAcceptedTokens]->GetStorageShape();
    const gert::Shape& nw  = paged_shapes[kNormWeight]->GetStorageShape();
    if (!CheckRank(context, "[MegaGdnMtpDecode][paged]", "qkv", qkv, 2, "[max_tokens, conv_dim]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "z", z, 3, "[max_tokens, nv, 128]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "b", b, 2, "[max_tokens, nv]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "a", a, 2, "[max_tokens, nv]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "convWeight", cw, 2, "[4, conv_dim]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "convState", cs, 1, "[flat_conv_bank]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "aLog", al, 1, "[nv]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "dtBias", dt, 1, "[nv]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "ssmState", ss, 1, "[flat_ssm_bank]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "readStateIndices(pages)", pg, 2, "[B, query_cap]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "writeStateIndices(starts)", st, 1, "[B+1]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "numAcceptedTokens", ac, 1, "[B]") ||
        !CheckRank(context, "[MegaGdnMtpDecode][paged]", "normWeight", nw, 1, "[128]")) {
      return ge::GRAPH_FAILED;
    }
    const int64_t max_tokens = qkv.GetDim(0);
    const int64_t conv_dim   = qkv.GetDim(1);
    const int64_t nv         = z.GetDim(1);
    const int64_t batch_sz   = pg.GetDim(0);
    const int64_t q_cap      = pg.GetDim(1);
    const int64_t st_slots   = *state_slots_ptr;
    const int64_t cs_stride  = *conv_stride_ptr;
    const int64_t ss_stride  = *ssm_stride_ptr;
    if (max_tokens < 1) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid max_tokens=%lld from qkv%s (must be >= 1)",
                static_cast<long long>(max_tokens), ShapeToStr(qkv).c_str());
      return ge::GRAPH_FAILED;
    }
    if (batch_sz < 1 || batch_sz > 64) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid batch_size=%lld from readStateIndices(pages)%s (must be in [1, 64])",
                static_cast<long long>(batch_sz), ShapeToStr(pg).c_str());
      return ge::GRAPH_FAILED;
    }
    if (q_cap < 1 || q_cap > kMaxSequenceLength) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid query_cap=%lld from readStateIndices(pages)%s (must be in [1, %lld])",
                static_cast<long long>(q_cap), ShapeToStr(pg).c_str(),
                static_cast<long long>(kMaxSequenceLength));
      return ge::GRAPH_FAILED;
    }
    if (q_cap != *query_cap_ptr) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] readStateIndices(pages) dim[1]=%lld does not match attr 'queryCap'=%lld",
                static_cast<long long>(q_cap), static_cast<long long>(*query_cap_ptr));
      return ge::GRAPH_FAILED;
    }
    if (st_slots < 1) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] attr 'stateSlots'=%lld must be >= 1",
                static_cast<long long>(st_slots));
      return ge::GRAPH_FAILED;
    }
    if (conv_dim <= 0 || conv_dim % kHeadDim != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid conv_dim=%lld from qkv%s (must be > 0 and divisible by head_dim=%lld)",
                static_cast<long long>(conv_dim), ShapeToStr(qkv).c_str(),
                static_cast<long long>(kHeadDim));
      return ge::GRAPH_FAILED;
    }
    const int64_t conv_heads = conv_dim / kHeadDim;
    if (nv <= 0 || nv >= conv_heads) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid nv=%lld from z%s for conv_dim=%lld (conv_dim/head_dim=%lld, require 0 < nv < conv_dim/head_dim)",
                static_cast<long long>(nv), ShapeToStr(z).c_str(),
                static_cast<long long>(conv_dim), static_cast<long long>(conv_heads));
      return ge::GRAPH_FAILED;
    }
    const int64_t qk_head_axes = conv_heads - nv;
    if (qk_head_axes <= 0 || qk_head_axes % 2 != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] invalid Q/K head width: conv_dim=%lld, nv=%lld -> qk_head_axes=(conv_dim/%lld - nv)=%lld (must be > 0 and even)",
                static_cast<long long>(conv_dim), static_cast<long long>(nv),
                static_cast<long long>(kHeadDim), static_cast<long long>(qk_head_axes));
      return ge::GRAPH_FAILED;
    }
    const int64_t nk = qk_head_axes / 2;
    if (!IsSupportedHeadGeometry(nk, nv)) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] unsupported head geometry: nk=%lld, nv=%lld (require nk in {1,2,4,8,16}, nv %% nk == 0, and 1 <= nv/nk <= 4)",
                static_cast<long long>(nk), static_cast<long long>(nv));
      return ge::GRAPH_FAILED;
    }
    if (!CheckShape(context, "[MegaGdnMtpDecode][paged]", "z", z, {max_tokens, nv, kHeadDim}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "b", b, {max_tokens, nv}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "a", a, {max_tokens, nv}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "convWeight", cw, {4, conv_dim}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "aLog", al, {nv}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "dtBias", dt, {nv}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "writeStateIndices(starts)", st, {batch_sz + 1}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "numAcceptedTokens", ac, {batch_sz}) ||
        !CheckShape(context, "[MegaGdnMtpDecode][paged]", "normWeight", nw, {kHeadDim})) {
      return ge::GRAPH_FAILED;
    }
    const int64_t conv_slot_width = (q_cap + 2) * conv_dim;
    if (cs_stride < conv_slot_width) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] attr 'convSlotStride'=%lld < (queryCap(%lld) + 2) * conv_dim(%lld) = %lld",
                static_cast<long long>(cs_stride), static_cast<long long>(q_cap),
                static_cast<long long>(conv_dim), static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    const int64_t ssm_slot_width = nv * kHeadDim * kHeadDim;
    if (ss_stride < ssm_slot_width) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] attr 'ssmSlotStride'=%lld < nv(%lld) * %lld * %lld = %lld",
                static_cast<long long>(ss_stride), static_cast<long long>(nv),
                static_cast<long long>(kHeadDim), static_cast<long long>(kHeadDim),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
    int64_t cs_slots_span = 0;
    int64_t min_cs_span = 0;
    if (__builtin_mul_overflow(st_slots - 1, cs_stride, &cs_slots_span) ||
        __builtin_add_overflow(cs_slots_span, conv_slot_width, &min_cs_span)) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] required convState span overflows int64 (stateSlots=%lld, convSlotStride=%lld, slot_width=%lld)",
                static_cast<long long>(st_slots), static_cast<long long>(cs_stride),
                static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    if (cs.GetDim(0) < min_cs_span) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] input 'convState' len=%lld < required span=%lld ((stateSlots=%lld - 1) * convSlotStride=%lld + %lld)",
                static_cast<long long>(cs.GetDim(0)), static_cast<long long>(min_cs_span),
                static_cast<long long>(st_slots), static_cast<long long>(cs_stride),
                static_cast<long long>(conv_slot_width));
      return ge::GRAPH_FAILED;
    }
    int64_t ss_slots_span = 0;
    int64_t min_ss_span = 0;
    if (__builtin_mul_overflow(st_slots - 1, ss_stride, &ss_slots_span) ||
        __builtin_add_overflow(ss_slots_span, ssm_slot_width, &min_ss_span)) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] required ssmState span overflows int64 (stateSlots=%lld, ssmSlotStride=%lld, slot_width=%lld)",
                static_cast<long long>(st_slots), static_cast<long long>(ss_stride),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
    if (ss.GetDim(0) < min_ss_span) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] input 'ssmState' len=%lld < required span=%lld ((stateSlots=%lld - 1) * ssmSlotStride=%lld + %lld)",
                static_cast<long long>(ss.GetDim(0)), static_cast<long long>(min_ss_span),
                static_cast<long long>(st_slots), static_cast<long long>(ss_stride),
                static_cast<long long>(ssm_slot_width));
      return ge::GRAPH_FAILED;
    }
    const auto* paged_ssm_desc = context->GetInputDesc(kSsmState);
    if (paged_ssm_desc == nullptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] input 'ssmState' (index 8) desc is nullptr");
      return ge::GRAPH_FAILED;
    }
    const ge::DataType paged_ssm_dtype = paged_ssm_desc->GetDataType();
    const auto* paged_ssm_out_desc = context->GetOutputDesc(2);
    if (paged_ssm_out_desc != nullptr &&
        paged_ssm_out_desc->GetDataType() != paged_ssm_dtype) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] output 'ssmStateOut' dtype=%s does not match input 'ssmState' dtype=%s",
                DtypeToStr(paged_ssm_out_desc->GetDataType()).c_str(),
                DtypeToStr(paged_ssm_dtype).c_str());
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
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] unsupported 'ssmState' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
                DtypeToStr(paged_ssm_dtype).c_str());
      return ge::GRAPH_FAILED;
    }
    if (cs_stride % 16 != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] convSlotStride=%lld elems (2B/elem) is not 32B-aligned (must be a multiple of 16 BF16 elements)",
                static_cast<long long>(cs_stride));
      return ge::GRAPH_FAILED;
    }
    const int64_t ssm_align_elems = 32 / paged_ssm_elem_bytes;
    if (ss_stride % ssm_align_elems != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] ssmSlotStride=%lld elems (%lldB/elem for dtype=%s) is not 32B-aligned (must be a multiple of %lld elements)",
                static_cast<long long>(ss_stride),
                static_cast<long long>(paged_ssm_elem_bytes),
                DtypeToStr(paged_ssm_dtype).c_str(),
                static_cast<long long>(ssm_align_elems));
      return ge::GRAPH_FAILED;
    }
    const uint32_t aiv_cores   = platform.GetCoreNumAiv();
    if (aiv_cores == 0) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] invalid platform aiv_cores=0");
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
    auto* raw_tiling = context->GetRawTilingData();
    if (raw_tiling == nullptr || raw_tiling->GetData() == nullptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] context->GetRawTilingData() or its buffer is nullptr");
      return ge::GRAPH_FAILED;
    }
    if (raw_tiling->GetCapacity() < tiling.GetDataSize()) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][paged] raw tiling buffer capacity=%llu < required size=%llu",
                static_cast<unsigned long long>(raw_tiling->GetCapacity()),
                static_cast<unsigned long long>(tiling.GetDataSize()));
      return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
    raw_tiling->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(paged_state_key_offset + tkey);
    context->SetBlockDim(bdim);
    if (use_balanced) {
      if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] SetScheduleMode(1) failed");
        return ge::GRAPH_FAILED;
      }
    }
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][paged] context->GetWorkspaceSizes(1) returned nullptr");
      return ge::GRAPH_FAILED;
    }
    ws[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
  }

  if (attrs_early != nullptr) {
    const auto* conv_stride_np = attrs_early->GetAttrPointer<int64_t>(kConvSlotStrideAttr);
    if (conv_stride_np != nullptr && *conv_stride_np != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] non-zero attr 'convSlotStride'=%lld is only supported when pagedSsmMode=true (got pagedSsmMode=false)",
                static_cast<long long>(*conv_stride_np));
      return ge::GRAPH_FAILED;
    }
    const auto* ssm_stride_np = attrs_early->GetAttrPointer<int64_t>(kSsmSlotStrideAttr);
    if (ssm_stride_np != nullptr && *ssm_stride_np != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] non-zero attr 'ssmSlotStride'=%lld is only supported when pagedSsmMode=true (got pagedSsmMode=false)",
                static_cast<long long>(*ssm_stride_np));
      return ge::GRAPH_FAILED;
    }
    const auto* query_cap_np = attrs_early->GetAttrPointer<int64_t>(kQueryCapAttr);
    if (query_cap_np != nullptr && *query_cap_np != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] non-zero attr 'queryCap'=%lld is only supported when pagedSsmMode=true (got pagedSsmMode=false)",
                static_cast<long long>(*query_cap_np));
      return ge::GRAPH_FAILED;
    }
    const auto* state_slots_np = attrs_early->GetAttrPointer<int64_t>(kStateSlotsAttr);
    if (state_slots_np != nullptr && *state_slots_np != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode] non-zero attr 'stateSlots'=%lld is only supported when pagedSsmMode=true (got pagedSsmMode=false)",
                static_cast<long long>(*state_slots_np));
      return ge::GRAPH_FAILED;
    }
  }

  ShapeInfo info;
  if (GetShapeInfo(context, info) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  const auto* attrs = attrs_early;
  if (attrs == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] context->GetAttrs() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool* fla_ptr = attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (fla_ptr == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] attr[0] 'flaSsmStateLayout' is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool is_fla = *fla_ptr;

  const ge::DataType ssm_dtype = info.ssm_dtype;
  const auto* ssm_out_desc = context->GetOutputDesc(2);
  if (ssm_out_desc != nullptr && ssm_out_desc->GetDataType() != ssm_dtype) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] output 'ssmStateOut' dtype=%s does not match input 'ssmState' dtype=%s",
              DtypeToStr(ssm_out_desc->GetDataType()).c_str(),
              DtypeToStr(ssm_dtype).c_str());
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
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] unsupported 'ssmState' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
              DtypeToStr(ssm_dtype).c_str());
    return ge::GRAPH_FAILED;
  }

  const uint32_t aiv_cores = platform.GetCoreNumAiv();
  if (aiv_cores == 0) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] invalid platform aiv_cores=0");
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
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] computed block_dim=0 (B=%lld, S=%lld, NK=%lld, NV=%lld, aiv_cores=%u, tiling_key=%llu)",
              static_cast<long long>(info.batch_size), static_cast<long long>(info.sequence_length),
              static_cast<long long>(info.num_k_heads), static_cast<long long>(info.num_v_heads),
              static_cast<unsigned int>(aiv_cores),
              static_cast<unsigned long long>(state_key_offset + tiling_key));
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
  auto* raw_tiling = context->GetRawTilingData();
  if (raw_tiling == nullptr || raw_tiling->GetData() == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] context->GetRawTilingData() or its buffer is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (raw_tiling->GetCapacity() < tiling.GetDataSize()) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode] raw tiling buffer capacity=%llu < required size=%llu",
              static_cast<unsigned long long>(raw_tiling->GetCapacity()),
              static_cast<unsigned long long>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
  raw_tiling->SetDataSize(tiling.GetDataSize());
  context->SetTilingKey(state_key_offset + tiling_key);
  context->SetBlockDim(block_dim);
  if (use_head_balanced) {
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode] SetScheduleMode(1) failed");
      return ge::GRAPH_FAILED;
    }
  }

  size_t* workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode] context->GetWorkspaceSizes(1) returned nullptr");
    return ge::GRAPH_FAILED;
  }
  size_t user_ws = 0;
  if (use_head_balanced) {
    const size_t raw_bytes =
        static_cast<size_t>(info.batch_size) *
        static_cast<size_t>(info.sequence_length) *
        static_cast<size_t>(2 * info.num_k_heads) *
        static_cast<size_t>(kHeadDim) * sizeof(float);
    user_ws = (raw_bytes + 511u) & ~static_cast<size_t>(511u);
  }
  workspace_sizes[0] = platform.GetLibApiWorkSpaceSize() + user_ws;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnMtpDecode).Tiling(MegaGdnMtpDecodeTiling);

}  // namespace optiling
