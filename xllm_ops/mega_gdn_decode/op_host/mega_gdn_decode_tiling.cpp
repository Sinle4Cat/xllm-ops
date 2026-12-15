#include "mega_gdn_decode_tiling.h"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>

#include "log/ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// This implementation include depends on the complete CANN host declarations.
#include "mega_gdn_decode_tiling_a5.inc"

namespace optiling {

namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kConvStateLen = 3;
constexpr int64_t kMaxNumCacheSlots = 1024;
constexpr int64_t kMaxBatchSize = 32;
constexpr size_t kFlaSsmStateLayoutAttr = 0;

// Multi-concurrency kernel templates:
//   101 / 111 : SMALL_SINGLE_GRP   (qkGroups <= aivCoreNum: 1 QK-group/core, zero-sync AIV_ONLY, B=1..6!)
//   102 / 112 : UPFRONT_COALESCED  (qkGroups >  aivCoreNum, single-batch & maxGrp*tiles<=16 & maxGrp<=4:
//                                   Bresenham batch-major zero-sync AIV_ONLY, 1-shot upfront coalesced
//                                   Conv1d+SiLU+NormQK, ZERO Conv DMAs in SSM loop, ZERO V->S gate stall!
//                                   Primary B=8, 12, 16, 24 & TP2/TP4/27B/NV8/NV32 engine!)
//   103 / 113 : MULTI_GRP_STREAM   (qkGroups >  aivCoreNum, large multi-batch / TP1 / B=32:
//                                   Bresenham batch-major zero-sync AIV_ONLY with overlapped per-group Conv1d
//                                   and ZERO V->S gate stall!)
//   2001/2011 : SPLIT_INDICES      (2D [B, 2] state indices with -1 padding, MIX_AIV_1_0 0:1)
constexpr uint64_t kKeySmallSingleFla = 101;
constexpr uint64_t kKeySmallSingleNonFla = 111;
constexpr uint64_t kKeyUpfrontPureFla = 104;
constexpr uint64_t kKeyUpfrontPureNonFla = 114;
constexpr uint64_t kKeyUpfrontCoalescedFla = 102;
constexpr uint64_t kKeyUpfrontCoalescedNonFla = 112;
constexpr uint64_t kKeyMultiGrpStreamFla = 103;
constexpr uint64_t kKeyMultiGrpStreamNonFla = 113;
constexpr uint64_t kKeySplitIdxFla = 2001;
constexpr uint64_t kKeySplitIdxNonFla = 2011;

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
    OPS_LOG_E(context, "[MegaGdnDecode] input 'qkv' (index 0) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (zShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'z' (index 1) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (convWeightShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'convWeight' (index 4) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (convStateShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'convState' (index 5) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (ssmStateShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'ssmState' (index 8) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (readStateIndicesShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'readStateIndices' (index 9) shape is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (writeStateIndicesShape == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'writeStateIndices' (index 10) shape is nullptr");
    return ge::GRAPH_FAILED;
  }

  const gert::Shape& qkv = qkvShape->GetStorageShape();
  const gert::Shape& z = zShape->GetStorageShape();
  const gert::Shape& convWeight = convWeightShape->GetStorageShape();
  const gert::Shape& convState = convStateShape->GetStorageShape();
  const gert::Shape& ssmState = ssmStateShape->GetStorageShape();
  const gert::Shape& readStateIndices = readStateIndicesShape->GetStorageShape();
  const gert::Shape& writeStateIndices = writeStateIndicesShape->GetStorageShape();
  if (qkv.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'qkv' rank must be 2 ([B, convDim]), got %zu with shape %s",
              qkv.GetDimNum(), ShapeToStr(qkv).c_str());
    return ge::GRAPH_FAILED;
  }
  if (z.GetDimNum() != 3) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'z' rank must be 3 ([B, numVHeads, 128]), got %zu with shape %s",
              z.GetDimNum(), ShapeToStr(z).c_str());
    return ge::GRAPH_FAILED;
  }
  if (convWeight.GetDimNum() != 2) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convWeight' rank must be 2 ([4, convDim]), got %zu with shape %s",
              convWeight.GetDimNum(), ShapeToStr(convWeight).c_str());
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDimNum() != 3) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convState' rank must be 3 ([slots, 3, convDim]), got %zu with shape %s",
              convState.GetDimNum(), ShapeToStr(convState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDimNum() != 4) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'ssmState' rank must be 4 ([slots, numVHeads, 128, 128]), got %zu with shape %s",
              ssmState.GetDimNum(), ShapeToStr(ssmState).c_str());
    return ge::GRAPH_FAILED;
  }

  batchSize = qkv.GetDim(0);
  if (batchSize < 1 || batchSize > kMaxBatchSize) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] invalid batchSize=%lld from qkv%s (must be in [1, %lld])",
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
              "[MegaGdnDecode] state indices shape mismatch: readStateIndices=%s, writeStateIndices=%s (expected both [%lld] or both [%lld, 2])",
              ShapeToStr(readStateIndices).c_str(),
              ShapeToStr(writeStateIndices).c_str(),
              static_cast<long long>(batchSize),
              static_cast<long long>(batchSize));
    return ge::GRAPH_FAILED;
  }
  const int64_t convDim = qkv.GetDim(1);
  if (convDim <= 0 || convDim % kHeadDim != 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] invalid convDim=%lld from qkv%s (must be > 0 and divisible by headDim=%lld)",
              static_cast<long long>(convDim), ShapeToStr(qkv).c_str(),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  numVHeads = z.GetDim(1);
  const int64_t convHeads = convDim / kHeadDim;
  if (numVHeads <= 0 || numVHeads >= convHeads) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] invalid numVHeads=%lld from z%s for convDim=%lld (convDim/headDim=%lld, require 0 < numVHeads < convDim/headDim)",
              static_cast<long long>(numVHeads), ShapeToStr(z).c_str(),
              static_cast<long long>(convDim), static_cast<long long>(convHeads));
    return ge::GRAPH_FAILED;
  }
  const int64_t qkHeadAxes = convHeads - numVHeads;
  if (qkHeadAxes <= 0 || qkHeadAxes % 2 != 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] invalid Q/K head width: convDim=%lld, numVHeads=%lld -> qkHeadAxes=(convDim/%lld - numVHeads)=%lld (must be > 0 and even)",
              static_cast<long long>(convDim), static_cast<long long>(numVHeads),
              static_cast<long long>(kHeadDim), static_cast<long long>(qkHeadAxes));
    return ge::GRAPH_FAILED;
  }
  if (z.GetDim(0) != batchSize || z.GetDim(2) != kHeadDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'z' shape mismatch: got %s, expected [%lld, %lld, %lld]",
              ShapeToStr(z).c_str(), static_cast<long long>(batchSize),
              static_cast<long long>(numVHeads), static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }
  if (convWeight.GetDim(0) != 4 || convWeight.GetDim(1) != convDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convWeight' shape mismatch: got %s, expected [4, %lld]",
              ShapeToStr(convWeight).c_str(), static_cast<long long>(convDim));
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(convState.GetDim(0)), ShapeToStr(convState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!splitIndices && convState.GetDim(0) > kMaxNumCacheSlots) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convState' dim[0] (slots)=%lld exceeds max=%lld when splitIndices=0",
              static_cast<long long>(convState.GetDim(0)),
              static_cast<long long>(kMaxNumCacheSlots));
    return ge::GRAPH_FAILED;
  }
  if (convState.GetDim(1) != kConvStateLen || convState.GetDim(2) != convDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'convState' shape mismatch: got %s, expected [%lld, %lld, %lld]",
              ShapeToStr(convState).c_str(), static_cast<long long>(convState.GetDim(0)),
              static_cast<long long>(kConvStateLen), static_cast<long long>(convDim));
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDim(0) < 1) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'ssmState' dim[0] (slots)=%lld must be >= 1 (shape=%s)",
              static_cast<long long>(ssmState.GetDim(0)), ShapeToStr(ssmState).c_str());
    return ge::GRAPH_FAILED;
  }
  if (!splitIndices && ssmState.GetDim(0) != convState.GetDim(0)) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'ssmState' dim[0]=%lld must match convState dim[0]=%lld when splitIndices=0",
              static_cast<long long>(ssmState.GetDim(0)),
              static_cast<long long>(convState.GetDim(0)));
    return ge::GRAPH_FAILED;
  }
  if (ssmState.GetDim(1) != numVHeads || ssmState.GetDim(2) != kHeadDim ||
      ssmState.GetDim(3) != kHeadDim) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] input 'ssmState' shape mismatch: got %s, expected [%lld, %lld, %lld, %lld]",
              ShapeToStr(ssmState).c_str(), static_cast<long long>(ssmState.GetDim(0)),
              static_cast<long long>(numVHeads), static_cast<long long>(kHeadDim),
              static_cast<long long>(kHeadDim));
    return ge::GRAPH_FAILED;
  }

  numKHeads = qkHeadAxes / 2;
  if (!IsSupportedShape(numKHeads, numVHeads)) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] unsupported head geometry: numKHeads=%lld, numVHeads=%lld (require numKHeads in {1,2,4,8,16}, numVHeads %% numKHeads == 0, and 1 <= numVHeads/numKHeads <= 4)",
              static_cast<long long>(numKHeads), static_cast<long long>(numVHeads));
    return ge::GRAPH_FAILED;
  }
  convTileCount = convHeads;
  return ge::GRAPH_SUCCESS;
}

uint32_t CeilDivU32(uint32_t value, uint32_t divisor) {
  return divisor == 0 ? 0 : (value + divisor - 1) / divisor;
}

// Compute the smallest batch-aligned active core count (<= aivCoreNum) that
// keeps the same peak groups-per-core as using all aivCoreNum cores.
// Adapts automatically to any hardware AIV count (e.g. 48 on 910_93/910B1/B2,
// 40 on 910B3/B4): guarantees zero batch-boundary crossing so fast Upfront
// engines stay eligible when aivCoreNum does not divide batchSize (e.g. B=12,16
// on 40-AIV), and avoids redundant active cores when peak work is unchanged
// (e.g. B=8, NK=8 -> 32c instead of 48c/40c).
uint32_t ResolveUpfrontCoreNum(uint32_t batchSize, uint32_t numKHeads,
                               uint32_t aivCoreNum) {
  const uint32_t qkGroups = batchSize * numKHeads;
  if (qkGroups == 0 || aivCoreNum == 0) {
    return aivCoreNum;
  }
  if (qkGroups <= aivCoreNum) {
    return qkGroups;
  }
  const uint32_t maxGrpsAtFull = CeilDivU32(qkGroups, aivCoreNum);
  const uint32_t minCoresPerBatch = CeilDivU32(numKHeads, maxGrpsAtFull);
  const uint32_t alignedCores = batchSize * minCoresPerBatch;
  return (alignedCores <= aivCoreNum) ? alignedCores : aivCoreNum;
}

bool AllCoresSingleBatchUpfront(uint32_t B, uint32_t NK, uint32_t NV, uint32_t coreNum,
                                uint32_t maxGrp, uint32_t maxTiles, uint32_t maxHeads) {
  const uint32_t totalGroups = B * NK;
  const uint32_t ratio = NV / NK;
  const uint32_t tilesPerGrp = 2 + ratio;
  for (uint32_t c = 0; c < coreNum; ++c) {
    const uint32_t gs = (c * totalGroups) / coreNum;
    const uint32_t ge = ((c + 1) * totalGroups) / coreNum;
    if (ge <= gs) continue;
    const uint32_t cnt = ge - gs;
    if (cnt > maxGrp || cnt * tilesPerGrp > maxTiles || cnt * ratio > maxHeads) return false;
    if (gs / NK != (ge - 1) / NK) return false;
  }
  return true;
}

}  // namespace

static ge::graphStatus MegaGdnDecodeTiling(gert::TilingContext* context) {
  if (context == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] context is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto* platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] context->GetPlatformInfo() is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(platformInfo);
  if (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
    return gdn_a5_backend::optiling::MegaGdnDecodeTiling(context);
  }

  int64_t batchSize = 0;
  int64_t convTileCount = 0;
  int64_t numVHeads = 0;
  int64_t numKHeads = 0;
  bool splitIndices = false;
  if (GetShapeInfo(context, batchSize, convTileCount, numVHeads, numKHeads,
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
    OPS_LOG_E(context, "[MegaGdnDecode] context->GetRawTilingData() or its buffer is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (rawTiling->GetCapacity() < tiling.GetDataSize()) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] raw tiling buffer capacity=%llu < required size=%llu",
              static_cast<unsigned long long>(rawTiling->GetCapacity()),
              static_cast<unsigned long long>(tiling.GetDataSize()));
    return ge::GRAPH_FAILED;
  }
  tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tiling.GetDataSize());

  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] context->GetAttrs() is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool* flaSsmStateLayout =
      attrs->GetAttrPointer<bool>(kFlaSsmStateLayoutAttr);
  if (flaSsmStateLayout == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] attr[0] 'flaSsmStateLayout' is nullptr");
    return ge::GRAPH_FAILED;
  }
  const bool isFla = *flaSsmStateLayout;

  const uint32_t aivCoreNum = platform.GetCoreNumAiv();
  if (aivCoreNum == 0) {
    OPS_LOG_E(context, "[MegaGdnDecode] invalid platform aivCoreNum=0");
    return ge::GRAPH_FAILED;
  }
  const uint32_t totalHeads = static_cast<uint32_t>(batchSize * numVHeads);
  const uint32_t qkGroups = static_cast<uint32_t>(batchSize * numKHeads);
  const uint32_t convTasks = static_cast<uint32_t>(convTileCount);

  const auto* ssmDesc = context->GetInputDesc(8);
  const auto* ssmOutDesc = context->GetOutputDesc(2);
  if (ssmDesc == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] input 'ssmState' (index 8) desc is nullptr");
    return ge::GRAPH_FAILED;
  }
  const ge::DataType ssmDtype = ssmDesc->GetDataType();
  if (ssmOutDesc != nullptr && ssmOutDesc->GetDataType() != ssmDtype) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] output 'ssmStateOut' dtype=%s does not match input 'ssmState' dtype=%s",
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
              "[MegaGdnDecode] unsupported 'ssmState' dtype=%s (supported: FLOAT32, FLOAT16, BF16)",
              DtypeToStr(ssmDtype).c_str());
    return ge::GRAPH_FAILED;
  }

  const uint32_t upfrontCoreNum = ResolveUpfrontCoreNum(
      static_cast<uint32_t>(batchSize), static_cast<uint32_t>(numKHeads),
      aivCoreNum);
  uint64_t tilingKey = 0;
  uint32_t blockDim = aivCoreNum;

  if (stateKeyOffset == 0) {
    if (splitIndices) {
      tilingKey = isFla ? kKeySplitIdxFla : kKeySplitIdxNonFla;
      blockDim = std::min(std::max(convTasks, totalHeads), aivCoreNum);
    } else if (qkGroups <= aivCoreNum) {
      tilingKey = isFla ? kKeySmallSingleFla : kKeySmallSingleNonFla;
      blockDim = qkGroups;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 3, 12, 8)) {
      // Primary zero-bubble pure-burst upfront engine (batch-aligned core count).
      tilingKey = isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla;
      blockDim = upfrontCoreNum;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 4, 16, 16)) {
      // Upfront coalesced engine (batch-aligned core count).
      tilingKey = isFla ? kKeyUpfrontCoalescedFla : kKeyUpfrontCoalescedNonFla;
      blockDim = upfrontCoreNum;
    } else {
      tilingKey = isFla ? kKeyMultiGrpStreamFla : kKeyMultiGrpStreamNonFla;
      blockDim = aivCoreNum;
    }
  } else {
    // Low-precision (FP16 / BF16) ssm_state storage with FP32 UB recurrence:
    //   +104/+114 : 3-buffer (hFp32 64KB + in16 32KB + out16 32KB) zero-bubble upfront engine
    //   +103/+113 : 3-buffer multi-group streaming engine (large batch / TP=1 / B=32)
    //   +2001/+2011 : 3-buffer splitIndices engine (2D [B, 2] with -1 padding)
    if (splitIndices) {
      tilingKey = stateKeyOffset + (isFla ? kKeySplitIdxFla : kKeySplitIdxNonFla);
      blockDim = std::min(std::max(convTasks, totalHeads), aivCoreNum);
    } else if (qkGroups <= aivCoreNum) {
      tilingKey = stateKeyOffset + (isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla);
      blockDim = qkGroups;
    } else if (AllCoresSingleBatchUpfront(static_cast<uint32_t>(batchSize),
                                          static_cast<uint32_t>(numKHeads),
                                          static_cast<uint32_t>(numVHeads),
                                          upfrontCoreNum, 3, 12, 8)) {
      tilingKey = stateKeyOffset + (isFla ? kKeyUpfrontPureFla : kKeyUpfrontPureNonFla);
      blockDim = upfrontCoreNum;
    } else {
      tilingKey = stateKeyOffset + (isFla ? kKeyMultiGrpStreamFla : kKeyMultiGrpStreamNonFla);
      blockDim = aivCoreNum;
    }
  }

  if (blockDim == 0) {
    OPS_LOG_E(context,
              "[MegaGdnDecode] computed blockDim=0 (B=%lld, NK=%lld, NV=%lld, aivCoreNum=%u, tilingKey=%llu)",
              static_cast<long long>(batchSize), static_cast<long long>(numKHeads),
              static_cast<long long>(numVHeads), static_cast<unsigned int>(aivCoreNum),
              static_cast<unsigned long long>(tilingKey));
    return ge::GRAPH_FAILED;
  }
  context->SetTilingKey(tilingKey);
  context->SetBlockDim(blockDim);
  if (splitIndices) {
    if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
      OPS_LOG_E(context, "[MegaGdnDecode] SetScheduleMode(1) failed");
      return ge::GRAPH_FAILED;
    }
  }

  size_t* workspaceSizes = context->GetWorkspaceSizes(1);
  if (workspaceSizes == nullptr) {
    OPS_LOG_E(context, "[MegaGdnDecode] context->GetWorkspaceSizes(1) returned nullptr");
    return ge::GRAPH_FAILED;
  }
  workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaGdnDecode).Tiling(MegaGdnDecodeTiling);

}  // namespace optiling
