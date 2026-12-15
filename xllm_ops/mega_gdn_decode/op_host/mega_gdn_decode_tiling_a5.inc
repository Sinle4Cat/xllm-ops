// A5-only host implementation; included after the upstream headers.
namespace gdn_a5_backend {
using namespace ::optiling;

namespace optiling {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr int64_t kMaxBatchSize = 32;
constexpr size_t kFlaSsmStateLayoutAttr = 0;
constexpr uint64_t kNonFlaTilingKeyOffset = 10;
constexpr uint64_t kA5B4DeferredNormTilingKey = 101;
constexpr uint64_t kA5B4RegBaseTilingKey = 102;
constexpr uint64_t kA5B4RegBase2BTilingKey = 103;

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

bool IsSupportedShape(int64_t numKHeads, int64_t numVHeads) {
  if (numKHeads < 1 || numKHeads > 16 || (numKHeads & (numKHeads - 1)) != 0 ||
      numVHeads % numKHeads != 0) {
    return false;
  }
  const int64_t vHeadsPerK = numVHeads / numKHeads;
  return vHeadsPerK >= 1 && vHeadsPerK <= 4;
}

ge::graphStatus GetShapeInfo(gert::TilingContext* context,
                             int64_t& batchSize,
                             int64_t& convTileCount,
                             int64_t& numVHeads,
                             int64_t& numKHeads,
                             bool& splitIndices) {
  const auto* qkvShape = context->GetInputShape(0);
  const auto* zShape = context->GetInputShape(1);
  const auto* convWeightShape = context->GetInputShape(4);
  const auto* convStateShape = context->GetInputShape(5);
  const auto* ssmStateShape = context->GetInputShape(8);
  const auto* readStateIndicesShape = context->GetInputShape(9);
  const auto* writeStateIndicesShape = context->GetInputShape(10);
  if (qkvShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'qkv' (index 0) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (zShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'z' (index 1) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (convWeightShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'convWeight' (index 4) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (convStateShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'convState' (index 5) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (ssmStateShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'ssmState' (index 8) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (readStateIndicesShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'readStateIndices' (index 9) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (writeStateIndicesShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'writeStateIndices' (index 10) shape is nullptr");
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& qkv = qkvShape->GetStorageShape();
  const gert::Shape& z = zShape->GetStorageShape();
  const gert::Shape& convWeight = convWeightShape->GetStorageShape();
  const gert::Shape& convState = convStateShape->GetStorageShape();
  const gert::Shape& ssmState = ssmStateShape->GetStorageShape();
  const gert::Shape& readStateIndices =
      readStateIndicesShape->GetStorageShape();
  const gert::Shape& writeStateIndices =
      writeStateIndicesShape->GetStorageShape();
  if (qkv.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'qkv' rank must be 2 ([B, convDim]), got %zu with shape %s",
              qkv.GetDimNum(), ShapeToStr(qkv).c_str());
    return ge::GRAPH_FAILED;
  }
  if (z.GetDimNum() != 3) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'z' rank must be 3 ([B, numVHeads, 128]), got %zu with shape %s",
              z.GetDimNum(), ShapeToStr(z).c_str());
    return ge::GRAPH_FAILED;
  }
  if (convWeight.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convWeight' rank must be 2 ([4, convDim]), got %zu with shape %s",
              convWeight.GetDimNum(), ShapeToStr(convWeight).c_str());
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDimNum() != 3) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convState' rank must be 3 ([slots, 3, convDim]), got %zu with shape %s",
              convState.GetDimNum(), ShapeToStr(convState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDimNum() != 4) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'ssmState' rank must be 4 ([slots, numVHeads, 128, 128]), got %zu with shape %s",
              ssmState.GetDimNum(), ShapeToStr(ssmState).c_str());
    return ge::GRAPH_FAILED;
  }

  batchSize = qkv.GetDim(0);
  if (batchSize < 1 || batchSize > kMaxBatchSize) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] invalid batchSize=%lld from qkv%s (must be in [1, %lld])",
              static_cast<long long>(batchSize), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kMaxBatchSize));
    return ge::GRAPH_FAILED;
  }
  splitIndices = readStateIndices.GetDimNum() == 2;
  const bool validIndices =
      splitIndices ? readStateIndices.GetDim(0) == batchSize &&
                         readStateIndices.GetDim(1) == 2 &&
                         writeStateIndices.GetDimNum() == 2 &&
                         writeStateIndices.GetDim(0) == batchSize &&
                         writeStateIndices.GetDim(1) == 2
                   : readStateIndices.GetDimNum() == 1 &&
                         writeStateIndices.GetDimNum() == 1 &&
                         readStateIndices.GetDim(0) == batchSize &&
                         writeStateIndices.GetDim(0) == batchSize;
  if (!validIndices) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] state indices shape mismatch: readStateIndices=%s, writeStateIndices=%s (expected both [%lld] or both [%lld, 2])",
              ShapeToStr(readStateIndices).c_str(),
              ShapeToStr(writeStateIndices).c_str(),
              static_cast<long long>(batchSize),
              static_cast<long long>(batchSize));
    return ge::GRAPH_FAILED;
  }
  const int64_t convDim = qkv.GetDim(1);
  if (convDim <= 0 || convDim % kHeadDim != 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] invalid convDim=%lld from qkv%s (must be > 0 and divisible by headDim=%lld)",
              static_cast<long long>(convDim), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  numVHeads = z.GetDim(1);
  const int64_t convHeads = convDim / kHeadDim;
  if (numVHeads <= 0 || numVHeads >= convHeads) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] invalid numVHeads=%lld from z%s for convDim=%lld (convDim/headDim=%lld, require 0 < numVHeads < convDim/headDim)",
              static_cast<long long>(numVHeads), ShapeToStr(z).c_str(),
              static_cast<long long>(convDim), static_cast<long long>(convHeads));
    return ge::GRAPH_FAILED;
  }
  const int64_t qkHeadAxes = convHeads - numVHeads;
  if (qkHeadAxes <= 0 || qkHeadAxes % 2 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] invalid Q/K head width: convDim=%lld, numVHeads=%lld -> qkHeadAxes=(convDim/%lld - numVHeads)=%lld (must be > 0 and even)",
              static_cast<long long>(convDim), static_cast<long long>(numVHeads),
              static_cast<long long>(kHeadDim), static_cast<long long>(qkHeadAxes));
    return ge::GRAPH_FAILED;
  }
  if (z.GetDim(0) != batchSize || z.GetDim(2) != kHeadDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'z' shape mismatch: got %s, expected [%lld, %lld, %lld]",
              ShapeToStr(z).c_str(), static_cast<long long>(batchSize),
              static_cast<long long>(numVHeads), static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  if (convWeight.GetDim(0) != 4 || convWeight.GetDim(1) != convDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convWeight' shape mismatch: got %s, expected [4, %lld]",
              ShapeToStr(convWeight).c_str(), static_cast<long long>(convDim));
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(convState.GetDim(0)), ShapeToStr(convState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!splitIndices && convState.GetDim(0) > kMaxNumCacheSlots) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convState' dim[0] (slots)=%lld exceeds max=%lld when splitIndices=0",
              static_cast<long long>(convState.GetDim(0)),
              static_cast<long long>(kMaxNumCacheSlots));
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDim(1) != kConvStateLen || convState.GetDim(2) != convDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'convState' shape mismatch: got %s, expected [%lld, %lld, %lld]",
              ShapeToStr(convState).c_str(), static_cast<long long>(convState.GetDim(0)),
              static_cast<long long>(kConvStateLen), static_cast<long long>(convDim));
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'ssmState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(ssmState.GetDim(0)), ShapeToStr(ssmState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!splitIndices && ssmState.GetDim(0) != convState.GetDim(0)) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'ssmState' dim[0]=%lld must match convState dim[0]=%lld when splitIndices=0",
              static_cast<long long>(ssmState.GetDim(0)),
              static_cast<long long>(convState.GetDim(0)));
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDim(1) != numVHeads || ssmState.GetDim(2) != kHeadDim ||
      ssmState.GetDim(3) != kHeadDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] input 'ssmState' shape mismatch: got %s, expected [%lld, %lld, %lld, %lld]",
              ShapeToStr(ssmState).c_str(), static_cast<long long>(ssmState.GetDim(0)),
              static_cast<long long>(numVHeads), static_cast<long long>(kHeadDim),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }

  numKHeads = qkHeadAxes / 2;
  if (!IsSupportedShape(numKHeads, numVHeads)) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] unsupported head geometry: numKHeads=%lld, numVHeads=%lld (require numKHeads in {1,2,4,8,16}, numVHeads %% numKHeads == 0, and 1 <= numVHeads/numKHeads <= 4)",
              static_cast<long long>(numKHeads), static_cast<long long>(numVHeads));
    return ge::GRAPH_FAILED;
  }
  convTileCount = convHeads;
  return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus MegaGdnDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto* platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] context->GetPlatformInfo() is nullptr");
    return ge::GRAPH_FAILED;
  }
  int64_t batchSize = 0;
  int64_t convTileCount = 0;
  int64_t numVHeads = 0;
  int64_t numKHeads = 0;
  bool splitIndices = false;
  if (GetShapeInfo(context,
                   batchSize,
                   convTileCount,
                   numVHeads,
                   numKHeads,
                   splitIndices) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  MegaGdnDecodeTilingData tiling;
  tiling.set_batch_size(batchSize);
  tiling.set_state_index_width(splitIndices ? 2 : 1);
  tiling.set_num_k_heads(numKHeads);
  tiling.set_num_v_heads(numVHeads);
  auto* rawTiling = context->GetRawTilingData();
  if (rawTiling == nullptr || rawTiling->GetData() == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] context->GetRawTilingData() or its buffer is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (rawTiling->GetCapacity() < tiling.GetDataSize()) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] raw tiling buffer capacity=%llu < required size=%llu",
              static_cast<unsigned long long>(rawTiling->GetCapacity()),
              static_cast<unsigned long long>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());
  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] context->GetAttrs() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool* flaSsmStateLayout =
      attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (flaSsmStateLayout == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] attr[0] 'flaSsmStateLayout' is nullptr");
    return ge::GRAPH_FAILED;
  }
  const auto* ssmDesc = context->GetInputDesc(8);
  const auto* ssmOutDesc = context->GetOutputDesc(2);
  if (ssmDesc == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] input 'ssmState' (index 8) desc is nullptr");
    return ge::GRAPH_FAILED;
  }
  const ge::DataType ssmDtype = ssmDesc->GetDataType();
  if (ssmOutDesc != nullptr && ssmOutDesc->GetDataType() != ssmDtype) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] output 'ssmStateOut' dtype=%s does not match input 'ssmState' dtype=%s",
              DtypeToStr(ssmOutDesc->GetDataType()).c_str(),
              DtypeToStr(ssmDtype).c_str());
    return ge::GRAPH_FAILED;
  }
  uint64_t stateKeyOffset = 0;
  if (ssmDtype == ge::DT_FLOAT) {
    stateKeyOffset = 0;
  } else if (ssmDtype == ge::DT_FLOAT16) {
    stateKeyOffset = 10000;
  } else if (ssmDtype == ge::DT_BF16) {
    stateKeyOffset = 20000;
  } else {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] unsupported 'ssmState' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
              DtypeToStr(ssmDtype).c_str());
    return ge::GRAPH_FAILED;
  }

  auto platform = platform_ascendc::PlatformAscendC(platformInfo);
  const uint32_t aicCoreNum = platform.GetCoreNumAic();
  const uint32_t aivCoreNum = platform.GetCoreNumAiv();
  if (aivCoreNum == 0) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] invalid platform aivCoreNum=0");
    return ge::GRAPH_FAILED;
  }
  const bool isAscend950 =
      platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
  uint64_t ubSize = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  if (isAscend950 && ubSize < 192ULL * 1024ULL) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] insufficient UB size=%llu bytes on Ascend950 (require >= %llu bytes)",
              static_cast<unsigned long long>(ubSize),
              static_cast<unsigned long long>(192ULL * 1024ULL));
    return ge::GRAPH_FAILED;
  }
  // B=4 deferred-Norm FP32 uses <= 192 KiB UB; FP16/BF16 adds one 32-KiB
  // staging tile above TMP_UB (224 KiB total), fitting inside 248-KiB SKUs
  // (e.g., Ascend950PR_9579) with 24 KiB margin. Fall back to the general
  // <=192-KiB typed kernel if a SKU reports smaller UB capacity.
  const uint64_t requiredA5B4UbBytes =
      ssmDtype == ge::DT_FLOAT ? (192ULL * 1024ULL) : (224ULL * 1024ULL);
  const bool hasA5B4UbCapacity = ubSize >= requiredA5B4UbBytes;
  const uint32_t headCount = static_cast<uint32_t>(batchSize * numVHeads);
  const bool useA5B4DeferredNorm =
      *flaSsmStateLayout && isAscend950 && hasA5B4UbCapacity &&
      batchSize == 4 && numVHeads == 3 * numKHeads &&
      headCount > aivCoreNum && headCount <= 4 * aivCoreNum;
  // Keep the row-streaming RegBase experiment limited to the local 27B
  // TP1/TP2 head shapes.  Other A5 B4 ratio-3 shapes retain the proven
  // deferred-Norm implementation, and A2/A3 never select either A5 key.
  const bool useA5B4RegBase =
      useA5B4DeferredNorm && ((numKHeads == 16 && numVHeads == 48) ||
                              (numKHeads == 8 && numVHeads == 24));
  const bool useA5B4RegBase2B =
      *flaSsmStateLayout && isAscend950 && hasA5B4UbCapacity &&
      batchSize == 4 && numKHeads == 16 && numVHeads == 16 &&
      headCount > aivCoreNum && headCount <= 4 * aivCoreNum;
  uint64_t tilingKey =
      useA5B4RegBase2B
          ? kA5B4RegBase2BTilingKey
          : (useA5B4RegBase ? kA5B4RegBaseTilingKey
                            : (useA5B4DeferredNorm ? kA5B4DeferredNormTilingKey
                                                   : (batchSize == 1 ? 2 : 1)));
  if (!*flaSsmStateLayout) {
    tilingKey += kNonFlaTilingKeyOffset;
  }
  if (splitIndices) {
    tilingKey = *flaSsmStateLayout ? 2001 : 2011;
  }
  context->SetTilingKey(stateKeyOffset + tilingKey);

  const uint32_t convTaskCount = static_cast<uint32_t>(convTileCount);
  const uint32_t taskCount = batchSize == 1 && !isAscend950
                                 ? std::max((convTaskCount + 1) / 2, headCount)
                                 : std::max(convTaskCount, headCount);
  const uint32_t usedAivCoreNum = std::min(taskCount, aivCoreNum);
  const uint32_t blockDim =
      isAscend950
          ? usedAivCoreNum
          : platform.CalcTschBlockDim(usedAivCoreNum, aicCoreNum, aivCoreNum);
  if (blockDim == 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode][A5] computed blockDim=0 (B=%lld, NK=%lld, NV=%lld, aic=%u, aiv=%u, usedAiv=%u)",
              static_cast<long long>(batchSize), static_cast<long long>(numKHeads),
              static_cast<long long>(numVHeads), static_cast<unsigned int>(aicCoreNum),
              static_cast<unsigned int>(aivCoreNum), static_cast<unsigned int>(usedAivCoreNum));
    return ge::GRAPH_FAILED;
  }

  context->SetBlockDim(blockDim);
  if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] SetScheduleMode(1) failed");
    return ge::GRAPH_FAILED;
  }

  size_t* workspaceSizes = context->GetWorkspaceSizes(1);
  if (workspaceSizes == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode][A5] context->GetWorkspaceSizes(1) returned nullptr");
    return ge::GRAPH_FAILED;
  }
  workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

}  // namespace gdn_a5_backend
