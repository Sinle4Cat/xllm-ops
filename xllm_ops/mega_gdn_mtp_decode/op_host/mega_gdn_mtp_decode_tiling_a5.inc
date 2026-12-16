// A5-only host implementation; included after the upstream headers.
namespace gdn_a5_backend {
using namespace ::optiling;

namespace optiling {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMinSequenceLength = 2;
constexpr int64_t kMaxSequenceLength = 17;
constexpr int64_t kMaxBatchSize = 32;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr uint64_t kRequiredUbBytes = 175360;
constexpr uint64_t kQkGroupCacheRequiredUbBytes = 187936;
constexpr uint64_t kQkGroupCacheTilingKey = 208;
constexpr uint64_t kA5TwoOwnerQkGroupTilingKeyBase = 300;
constexpr uint64_t kA5RegBaseDeferredTilingKey = 403;
constexpr uint64_t kA5RegBaseTwoOwnerTilingKey = 503;
constexpr int64_t kMinDeferredNormSpeculativeTokens = 10;
constexpr uint64_t kDeferredNormRequiredUbBytes = 182816;
constexpr uint64_t kDeferredNormTilingKeyBase = 200;
constexpr int64_t kA5DeferredNormSpeculativeTokens = 3;
constexpr uint32_t kQkGroupCacheRequiredAivCores = 32;
constexpr uint32_t kAivPerA2A3MixedBlock = 2;
constexpr uint32_t kAivPerA5MixedBlock = 2;
constexpr size_t kFlaSsmStateLayoutAttr = 0;
constexpr uint64_t kNonFlaTilingKeyOffset = 1000;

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
  int64_t speculative_tokens = 0;
  int64_t sequence_length = 0;
  int64_t conv_state_length = 0;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  int64_t conv_tile_count = 0;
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
               const char* name,
               const gert::Shape& shape,
               size_t expected_rank,
               const char* layout_hint) {
  if (__builtin_expect(shape.GetDimNum() != expected_rank, 0)) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] input '%s' rank must be %zu (%s), got %zu with shape %s",
              name, expected_rank, layout_hint, shape.GetDimNum(),
              ShapeToStr(shape).c_str());
    return false;
  }
  return true;
}

bool CheckShape(gert::TilingContext* context,
                const char* name,
                const gert::Shape& shape,
                std::initializer_list<int64_t> expected) {
  if (__builtin_expect(!HasShape(shape, expected), 0)) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] input '%s' shape mismatch: got %s, expected %s",
              name, ShapeToStr(shape).c_str(),
              ExpectedDimsToStr(expected).c_str());
    return false;
  }
  return true;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context, ShapeInfo& info) {
  constexpr std::array<size_t, 13> kRequiredInputs = {kQkv,
                                                      kZ,
                                                      kB,
                                                      kA,
                                                      kConvWeight,
                                                      kConvState,
                                                      kALog,
                                                      kDtBias,
                                                      kSsmState,
                                                      kReadStateIndices,
                                                      kWriteStateIndices,
                                                      kNumAcceptedTokens,
                                                      kNormWeight};
  std::array<const gert::StorageShape*, 13> input_shapes{};
  for (const size_t index : kRequiredInputs) {
    input_shapes[index] = context->GetInputShape(index);
    if (input_shapes[index] == nullptr) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] input '%s' (index %zu) shape is nullptr",
                InputName(index), index);
      return ge::GRAPH_FAILED;
    }
    const auto* input_desc = context->GetInputDesc(index);
    if (input_desc == nullptr) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] input '%s' (index %zu) desc is nullptr",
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

  if (!CheckRank(context, "qkv", qkv, 3, "[B, S, convDim]") ||
      !CheckRank(context, "z", z, 4, "[B, S, NV, 128]") ||
      !CheckRank(context, "b", b, 3, "[B, S, NV]") ||
      !CheckRank(context, "a", a, 3, "[B, S, NV]") ||
      !CheckRank(context, "convWeight", conv_weight, 2, "[4, convDim]") ||
      !CheckRank(context, "convState", conv_state, 3, "[conv_slots, S+2, convDim]") ||
      !CheckRank(context, "aLog", a_log, 1, "[NV]") ||
      !CheckRank(context, "dtBias", dt_bias, 1, "[NV]") ||
      !CheckRank(context, "ssmState", ssm_state, 4, "[ssm_slots, NV, 128, 128]") ||
      !CheckRank(context, "numAcceptedTokens", accepted, 1, "[B]") ||
      !CheckRank(context, "normWeight", norm_weight, 1, "[128]")) {
    return ge::GRAPH_FAILED;
  }

  info.batch_size = qkv.GetDim(0);
  if (info.batch_size < 1 || info.batch_size > kMaxBatchSize) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid batch_size=%lld from qkv%s (must be in [1, %lld])",
              static_cast<long long>(info.batch_size), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kMaxBatchSize));
    return ge::GRAPH_FAILED;
  }
  info.sequence_length = qkv.GetDim(1);
  if (info.sequence_length < kMinSequenceLength ||
      info.sequence_length > kMaxSequenceLength) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid sequence_length=%lld from qkv%s (must be in [%lld, %lld])",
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
              "[MegaGdnMtpDecode][A5] state indices shape mismatch: readStateIndices=%s, writeStateIndices=%s (expected both [%lld] or both [%lld, 2])",
              ShapeToStr(read_indices).c_str(),
              ShapeToStr(write_indices).c_str(),
              static_cast<long long>(info.batch_size),
              static_cast<long long>(info.batch_size));
    return ge::GRAPH_FAILED;
  }
  const int64_t conv_dim = qkv.GetDim(2);
  if (conv_dim <= 0 || conv_dim % kHeadDim != 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid conv_dim=%lld from qkv%s (must be > 0 and divisible by head_dim=%lld)",
              static_cast<long long>(conv_dim), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  info.speculative_tokens = info.sequence_length - 1;
  info.conv_state_length = info.sequence_length + 2;
  info.num_v_heads = z.GetDim(2);
  const int64_t conv_heads = conv_dim / kHeadDim;
  if (info.num_v_heads <= 0 || info.num_v_heads >= conv_heads) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid num_v_heads=%lld from z%s for conv_dim=%lld (conv_dim/head_dim=%lld, require 0 < num_v_heads < conv_dim/head_dim)",
              static_cast<long long>(info.num_v_heads), ShapeToStr(z).c_str(),
              static_cast<long long>(conv_dim), static_cast<long long>(conv_heads));
    return ge::GRAPH_FAILED;
  }
  const int64_t qk_head_axes = conv_heads - info.num_v_heads;
  if (qk_head_axes <= 0 || qk_head_axes % 2 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid Q/K head width: conv_dim=%lld, num_v_heads=%lld -> qk_head_axes=(conv_dim/%lld - nv)=%lld (must be > 0 and even)",
              static_cast<long long>(conv_dim), static_cast<long long>(info.num_v_heads),
              static_cast<long long>(kHeadDim), static_cast<long long>(qk_head_axes));
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "z", z,
                  {info.batch_size, info.sequence_length, info.num_v_heads, kHeadDim}) ||
      !CheckShape(context, "b", b, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !CheckShape(context, "a", a, {info.batch_size, info.sequence_length, info.num_v_heads}) ||
      !CheckShape(context, "convWeight", conv_weight, {4, conv_dim})) {
    return ge::GRAPH_FAILED;
  }
  if (conv_state.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] input 'convState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(conv_state.GetDim(0)), ShapeToStr(conv_state).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!split_indices && conv_state.GetDim(0) > kMaxNumCacheSlots) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] input 'convState' dim[0] (slots)=%lld exceeds max=%lld when split_indices=0",
              static_cast<long long>(conv_state.GetDim(0)),
              static_cast<long long>(kMaxNumCacheSlots));
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "convState", conv_state,
                  {conv_state.GetDim(0), info.conv_state_length, conv_dim}) ||
      !CheckShape(context, "aLog", a_log, {info.num_v_heads}) ||
      !CheckShape(context, "dtBias", dt_bias, {info.num_v_heads})) {
    return ge::GRAPH_FAILED;
  }
  if (ssm_state.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] input 'ssmState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(ssm_state.GetDim(0)), ShapeToStr(ssm_state).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "ssmState", ssm_state,
                  {split_indices ? ssm_state.GetDim(0)
                                 : conv_state.GetDim(0) * info.sequence_length,
                   info.num_v_heads, kHeadDim, kHeadDim})) {
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(context, "numAcceptedTokens", accepted, {info.batch_size}) ||
      !CheckShape(context, "normWeight", norm_weight, {kHeadDim})) {
    return ge::GRAPH_FAILED;
  }

  info.num_k_heads = qk_head_axes / 2;
  if (!IsSupportedHeadGeometry(info.num_k_heads, info.num_v_heads)) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] unsupported head geometry: num_k_heads=%lld, num_v_heads=%lld (require num_k_heads in {1,2,4,8,16}, num_v_heads %% num_k_heads == 0, and 1 <= num_v_heads/num_k_heads <= 4)",
              static_cast<long long>(info.num_k_heads),
              static_cast<long long>(info.num_v_heads));
    return ge::GRAPH_FAILED;
  }
  info.conv_tile_count = conv_heads;
  return ge::GRAPH_SUCCESS;
}

uint64_t GetTilingKey(int64_t speculative_tokens) {
  switch (speculative_tokens) {
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
    case 8:
      return static_cast<uint64_t>(100 + speculative_tokens);
    default:
      return 100;
  }
}

}  // namespace

static ge::graphStatus MegaGdnMtpDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto* platform_info = context->GetPlatformInfo();
  if (platform_info == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] context->GetPlatformInfo() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const auto* early_attrs = context->GetAttrs();
  if (early_attrs != nullptr) {
    const bool* paged_ptr = early_attrs->GetAttrPointer<bool>(4);
    if (paged_ptr != nullptr && *paged_ptr) {
      OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] pagedSsmMode=true is not supported on Ascend950");
      return ge::GRAPH_FAILED;
    }
    const auto* conv_stride_ptr = early_attrs->GetAttrPointer<int64_t>(1);
    if (conv_stride_ptr != nullptr && *conv_stride_ptr != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] non-zero attr 'convSlotStride'=%lld is not supported on Ascend950 (paged/strided state is only supported on Ascend910B/910_93 with pagedSsmMode=true)",
                static_cast<long long>(*conv_stride_ptr));
      return ge::GRAPH_FAILED;
    }
    const auto* ssm_stride_ptr = early_attrs->GetAttrPointer<int64_t>(2);
    if (ssm_stride_ptr != nullptr && *ssm_stride_ptr != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] non-zero attr 'ssmSlotStride'=%lld is not supported on Ascend950 (paged/strided state is only supported on Ascend910B/910_93 with pagedSsmMode=true)",
                static_cast<long long>(*ssm_stride_ptr));
      return ge::GRAPH_FAILED;
    }
    const auto* query_cap_ptr = early_attrs->GetAttrPointer<int64_t>(5);
    if (query_cap_ptr != nullptr && *query_cap_ptr != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] non-zero attr 'queryCap'=%lld is not supported on Ascend950 (paged/strided state is only supported on Ascend910B/910_93 with pagedSsmMode=true)",
                static_cast<long long>(*query_cap_ptr));
      return ge::GRAPH_FAILED;
    }
    const auto* state_slots_ptr = early_attrs->GetAttrPointer<int64_t>(6);
    if (state_slots_ptr != nullptr && *state_slots_ptr != 0) {
      OPS_LOG_E(context,
                "[MegaGdnMtpDecode][A5] non-zero attr 'stateSlots'=%lld is not supported on Ascend950 (paged/strided state is only supported on Ascend910B/910_93 with pagedSsmMode=true)",
                static_cast<long long>(*state_slots_ptr));
      return ge::GRAPH_FAILED;
    }
  }
  ShapeInfo info;
  if (GetShapeInfo(context, info) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  const ge::DataType ssm_dtype = info.ssm_dtype;
  const auto* ssm_out_desc = context->GetOutputDesc(2);
  if (ssm_out_desc != nullptr && ssm_out_desc->GetDataType() != ssm_dtype) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] output 'ssmStateOut' dtype=%s does not match input 'ssmState' dtype=%s",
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
              "[MegaGdnMtpDecode][A5] unsupported 'ssmState' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
              DtypeToStr(ssm_dtype).c_str());
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(platform_info);
  uint64_t ub_size = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  if (ub_size < kRequiredUbBytes) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] insufficient UB size=%llu bytes (require >= %llu bytes)",
              static_cast<unsigned long long>(ub_size),
              static_cast<unsigned long long>(kRequiredUbBytes));
    return ge::GRAPH_FAILED;
  }
  const uint32_t aic_core_count = platform.GetCoreNumAic();
  const uint32_t aiv_core_count = platform.GetCoreNumAiv();
  if (aic_core_count == 0 || aiv_core_count == 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] invalid core count: aic=%u, aiv=%u (both must be > 0)",
              static_cast<unsigned int>(aic_core_count),
              static_cast<unsigned int>(aiv_core_count));
    return ge::GRAPH_FAILED;
  }
  const auto* attrs = early_attrs;
  if (attrs == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] context->GetAttrs() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool* fla_ssm_state_layout =
      attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (fla_ssm_state_layout == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] attr[0] 'flaSsmStateLayout' is nullptr");
    return ge::GRAPH_FAILED;
  }
  const uint32_t recurrent_tasks =
      static_cast<uint32_t>(info.batch_size * info.num_v_heads);
  const uint32_t conv_tasks = static_cast<uint32_t>(info.conv_tile_count);
  const bool is_ascend950 =
      platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
  const bool is_qk_group_cache_shape =
      info.speculative_tokens == 8 && info.batch_size == 4 &&
      info.num_k_heads == 8 && info.num_v_heads == 24;
  const bool is_a5_two_owner_qk_group_shape =
      (info.speculative_tokens == 3 || info.speculative_tokens == 8) &&
      info.batch_size == 4 && info.num_k_heads == 8 && info.num_v_heads == 24;
  const uint32_t qk_group_count =
      static_cast<uint32_t>(info.batch_size * info.num_k_heads);
  const uint32_t a5_mixed_aiv_core_count =
      std::min(aiv_core_count, aic_core_count * kAivPerA5MixedBlock);
  const uint32_t schedulable_aiv_core_count =
      is_ascend950 ? a5_mixed_aiv_core_count : aiv_core_count;
  const uint32_t min_two_owner_aiv_cores = (recurrent_tasks + 1) / 2;
  const uint32_t max_useful_two_owner_aiv_cores = 2 * qk_group_count;
  const bool use_a5_two_owner_qk_group =
      *fla_ssm_state_layout && is_ascend950 && is_a5_two_owner_qk_group_shape &&
      schedulable_aiv_core_count >= min_two_owner_aiv_cores &&
      ub_size >= kQkGroupCacheRequiredUbBytes;
  const uint32_t recurrent_dispatch_tasks =
      use_a5_two_owner_qk_group
          ? std::min(recurrent_tasks, max_useful_two_owner_aiv_cores)
          : recurrent_tasks;
  const uint32_t task_count = std::max(conv_tasks, recurrent_dispatch_tasks);
  const uint32_t used_aiv_cores =
      std::min(task_count, schedulable_aiv_core_count);
  const uint32_t block_dim =
      is_ascend950
          ? (used_aiv_cores + kAivPerA5MixedBlock - 1) / kAivPerA5MixedBlock
          : platform.CalcTschBlockDim(
                used_aiv_cores, aic_core_count, aiv_core_count);
  if (block_dim == 0) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] computed block_dim=0 (B=%lld, S=%lld, NK=%lld, NV=%lld, aic=%u, aiv=%u, used_aiv=%u)",
              static_cast<long long>(info.batch_size), static_cast<long long>(info.sequence_length),
              static_cast<long long>(info.num_k_heads), static_cast<long long>(info.num_v_heads),
              static_cast<unsigned int>(aic_core_count), static_cast<unsigned int>(aiv_core_count),
              static_cast<unsigned int>(used_aiv_cores));
    return ge::GRAPH_FAILED;
  }
  const uint32_t launched_aiv_cores = is_ascend950
                                          ? block_dim * kAivPerA5MixedBlock
                                          : block_dim * kAivPerA2A3MixedBlock;
  const bool use_qk_group_cache =
      *fla_ssm_state_layout && is_qk_group_cache_shape &&
      launched_aiv_cores >= kQkGroupCacheRequiredAivCores &&
      ub_size >= kQkGroupCacheRequiredUbBytes;
  const bool use_deferred_norm =
      *fla_ssm_state_layout &&
      (info.speculative_tokens >= kMinDeferredNormSpeculativeTokens ||
       (is_ascend950 &&
        info.speculative_tokens == kA5DeferredNormSpeculativeTokens)) &&
      ub_size >= kDeferredNormRequiredUbBytes;
  // Keep the row-streaming recurrent experiment isolated from the proven
  // MTP keys.  These are precisely the A5 B4/MTP3 model geometries exercised
  // by Qwen3.5-2B TP1 and Qwen3.5-27B TP1/TP2.  A2/A3, non-FLA layout, other
  // batches/token counts and all other head geometries retain their old key.
  const bool use_a5_regbase_two_owner =
      use_a5_two_owner_qk_group && info.speculative_tokens == 3;
  const bool use_a5_regbase_deferred =
      *fla_ssm_state_layout && is_ascend950 && use_deferred_norm &&
      info.speculative_tokens == 3 && info.batch_size == 4 &&
      info.num_k_heads == 16 &&
      (info.num_v_heads == 16 || info.num_v_heads == 48);
  uint64_t tiling_key = GetTilingKey(info.speculative_tokens);
  if (use_a5_regbase_two_owner) {
    tiling_key = kA5RegBaseTwoOwnerTilingKey;
  } else if (use_a5_regbase_deferred) {
    tiling_key = kA5RegBaseDeferredTilingKey;
  } else if (use_a5_two_owner_qk_group) {
    tiling_key = kA5TwoOwnerQkGroupTilingKeyBase +
                 static_cast<uint64_t>(info.speculative_tokens);
  } else if (use_qk_group_cache) {
    tiling_key = kQkGroupCacheTilingKey;
  } else if (use_deferred_norm) {
    tiling_key = kDeferredNormTilingKeyBase +
                 static_cast<uint64_t>(info.speculative_tokens);
  }
  if (!*fla_ssm_state_layout) {
    tiling_key += kNonFlaTilingKeyOffset;
  }

  MegaGdnMtpDecodeTilingData tiling;
  tiling.set_batch_size(info.batch_size);
  tiling.set_state_index_width(info.state_index_width);
  tiling.set_sequence_length(info.sequence_length);
  tiling.set_num_k_heads(info.num_k_heads);
  tiling.set_num_v_heads(info.num_v_heads);
  tiling.set_conv_slot_stride(0);
  tiling.set_ssm_slot_stride(0);
  tiling.set_state_slots(0);
  tiling.set_global_null(0);
  const size_t lib_workspace_size = platform.GetLibApiWorkSpaceSize();
  auto* raw_tiling = context->GetRawTilingData();
  if (raw_tiling == nullptr || raw_tiling->GetData() == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] context->GetRawTilingData() or its buffer is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (raw_tiling->GetCapacity() < tiling.GetDataSize()) {
    OPS_LOG_E(context,
              "[MegaGdnMtpDecode][A5] raw tiling buffer capacity=%llu < required size=%llu",
              static_cast<unsigned long long>(raw_tiling->GetCapacity()),
              static_cast<unsigned long long>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
  raw_tiling->SetDataSize(tiling.GetDataSize());
  context->SetTilingKey(state_key_offset + tiling_key);

  context->SetBlockDim(block_dim);
  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] SetScheduleMode(1) failed");
    return ge::GRAPH_FAILED;
  }

  size_t* workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes == nullptr) {
    OPS_LOG_E(context, "[MegaGdnMtpDecode][A5] context->GetWorkspaceSizes(1) returned nullptr");
    return ge::GRAPH_FAILED;
  }
  workspace_sizes[0] = lib_workspace_size;
  return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

}  // namespace gdn_a5_backend
