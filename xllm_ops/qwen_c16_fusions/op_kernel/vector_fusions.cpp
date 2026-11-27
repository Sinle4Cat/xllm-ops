// SPDX-License-Identifier: Apache-2.0

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHidden = 2048;
constexpr uint32_t kFiaTile = 1024;
constexpr uint32_t kBf16Block = 32 / sizeof(bfloat16_t);
constexpr int32_t kTokens = 16;
constexpr int32_t kExperts = 256;
constexpr int32_t kLocalExperts = 128;
constexpr int32_t kTop = 8;
constexpr int32_t kRoutes = kTokens * kTop;
constexpr int32_t kRouteSyncInts = kTokens * (32 / sizeof(int32_t));

template <HardEvent event>
__aicore__ inline void Fence() {
  SetFlag<event>(EVENT_ID0);
  WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR address) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  return tensor;
}

__aicore__ inline void RoundBf16(const LocalTensor<float>& value,
                                 const LocalTensor<bfloat16_t>& buffer,
                                 uint32_t elements) {
  Cast(buffer, value, RoundMode::CAST_RINT, elements);
  PipeBarrier<PIPE_V>();
  Cast(value, buffer, RoundMode::CAST_NONE, elements);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void SortDescending(const LocalTensor<float>& keys,
                                      const LocalTensor<int32_t>& order,
                                      const LocalTensor<float>& storage,
                                      int32_t elements) {
  const int32_t repeat = elements / 32;
  const uint32_t length = GetSortLen<float>(elements);
  auto pairs = storage[0];
  auto sorted = storage[length];
  auto scratch = storage[2 * length];
  CreateVecIndex(order, 0, elements);
  PipeBarrier<PIPE_V>();
  Concat(pairs, keys, scratch, repeat);
  PipeBarrier<PIPE_V>();
  Sort<float, true>(
      sorted, pairs, order.ReinterpretCast<uint32_t>(), scratch, repeat);
  PipeBarrier<PIPE_V>();
  Extract(keys, order.ReinterpretCast<uint32_t>(), sorted, repeat);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline int32_t RouteLowerBound(const LocalTensor<float>& keys,
                                          float target) {
  int32_t begin = 0;
  int32_t end = kRoutes;
  while (begin < end) {
    const int32_t middle = (begin + end) / 2;
    if (keys.GetValue(middle) > target) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return begin;
}
}  // namespace

// One AIV per row, with the three outputs of GammaAddRmsNorm.
extern "C" __global__ __aicore__ void qwen_c16_moe_tail(
    GM_ADDR routed,
    GM_ADDR shared,
    GM_ADDR gate,
    GM_ADDR residual,
    GM_ADDR gamma,
    GM_ADDR y,
    GM_ADDR rstd,
    GM_ADDR residualOut,
    float epsilon,
    uint32_t addGammaOffset) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const uint32_t row = GetBlockIdx();
  const uint32_t offset = row * kHidden;
  TPipe pipe;
  TBuf<TPosition::VECCALC> bfloatBuffer, floatBuffer;
  pipe.InitBuffer(bfloatBuffer,
                  (4 * kHidden + kBf16Block) * sizeof(bfloat16_t));
  pipe.InitBuffer(floatBuffer, (3 * kHidden + 32) * sizeof(float));

  auto bfloat = bfloatBuffer.Get<bfloat16_t>();
  auto sharedLocal = bfloat[0];
  auto routedLocal = bfloat[kHidden];
  auto residualLocal = bfloat[2 * kHidden];
  auto gammaLocal = bfloat[3 * kHidden];
  auto gateLocal = bfloat[4 * kHidden];
  auto work = floatBuffer.Get<float>();
  auto value = work[0];
  auto other = work[kHidden];
  auto reduceScratch = work[2 * kHidden];
  auto inverseRms = work[3 * kHidden];
  auto scalar = work[3 * kHidden + 8];

  const DataCopyExtParams gateCopy{1, sizeof(bfloat16_t), 0, 0, 0};
  const DataCopyPadExtParams<bfloat16_t> gatePad{false, 0, 0, 0};
  DataCopyPad(gateLocal, Gm<bfloat16_t>(gate)[row], gateCopy, gatePad);
  DataCopy(sharedLocal, Gm<bfloat16_t>(shared)[offset], kHidden);
  DataCopy(routedLocal, Gm<bfloat16_t>(routed)[offset], kHidden);
  DataCopy(residualLocal, Gm<bfloat16_t>(residual)[offset], kHidden);
  DataCopy(gammaLocal, Gm<bfloat16_t>(gamma), kHidden);
  Fence<HardEvent::MTE2_V>();

  Cast(scalar, gateLocal, RoundMode::CAST_NONE, 1);
  Cast(value, sharedLocal, RoundMode::CAST_NONE, kHidden);
  Cast(other, routedLocal, RoundMode::CAST_NONE, kHidden);
  Fence<HardEvent::V_S>();
  const float gateValue = scalar.GetValue(0);
  Muls(value, value, gateValue, kHidden);
  PipeBarrier<PIPE_V>();
  RoundBf16(value, sharedLocal, kHidden);
  Add(value, value, other, kHidden);
  PipeBarrier<PIPE_V>();
  RoundBf16(value, sharedLocal, kHidden);

  Cast(other, residualLocal, RoundMode::CAST_NONE, kHidden);
  PipeBarrier<PIPE_V>();
  Add(value, value, other, kHidden);
  PipeBarrier<PIPE_V>();
  RoundBf16(value, residualLocal, kHidden);

  Mul(other, value, value, kHidden);
  PipeBarrier<PIPE_V>();
  Muls(other, other, 1.0f / kHidden, kHidden);
  PipeBarrier<PIPE_V>();
  ReduceSum(inverseRms, other, reduceScratch, kHidden);
  PipeBarrier<PIPE_V>();
  Adds(inverseRms, inverseRms, epsilon, 1);
  Duplicate(scalar, 1.0f, 1);
  PipeBarrier<PIPE_V>();
  Sqrt(inverseRms, inverseRms, 1);
  PipeBarrier<PIPE_V>();
  Div(inverseRms, scalar, inverseRms, 1);
  Fence<HardEvent::V_MTE3>();
  const DataCopyExtParams rstdCopy{1, sizeof(float), 0, 0, 0};
  DataCopyPad(Gm<float>(rstd)[row], inverseRms, rstdCopy);
  DataCopy(Gm<bfloat16_t>(residualOut)[offset], residualLocal, kHidden);

  Fence<HardEvent::V_S>();
  Muls(value, value, inverseRms.GetValue(0), kHidden);
  PipeBarrier<PIPE_V>();
  RoundBf16(value, sharedLocal, kHidden);
  Cast(other, gammaLocal, RoundMode::CAST_NONE, kHidden);
  PipeBarrier<PIPE_V>();
  if (addGammaOffset != 0) {
    Adds(other, other, 1.0f, kHidden);
    PipeBarrier<PIPE_V>();
    RoundBf16(other, gammaLocal, kHidden);
  }
  Mul(value, value, other, kHidden);
  PipeBarrier<PIPE_V>();
  Cast(sharedLocal, value, RoundMode::CAST_RINT, kHidden);
  Fence<HardEvent::V_MTE3>();
  DataCopy(Gm<bfloat16_t>(y)[offset], sharedLocal, kHidden);
}

extern "C" __global__ __aicore__ void qwen_c16_fia_gate(GM_ADDR activation,
                                                        GM_ADDR gate,
                                                        GM_ADDR y) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const uint32_t offset = GetBlockIdx() * kFiaTile;
  TPipe pipe;
  TBuf<TPosition::VECCALC> bfloatBuffer, floatBuffer;
  pipe.InitBuffer(bfloatBuffer, 2 * kFiaTile * sizeof(bfloat16_t));
  pipe.InitBuffer(floatBuffer, 3 * kFiaTile * sizeof(float));

  auto bfloat = bfloatBuffer.Get<bfloat16_t>();
  auto activationLocal = bfloat[0];
  auto gateLocal = bfloat[kFiaTile];
  auto work = floatBuffer.Get<float>();
  auto value = work[0];
  auto sigmoid = work[kFiaTile];
  auto ones = work[2 * kFiaTile];

  DataCopy(activationLocal, Gm<bfloat16_t>(activation)[offset], kFiaTile);
  DataCopy(gateLocal, Gm<bfloat16_t>(gate)[offset], kFiaTile);
  Fence<HardEvent::MTE2_V>();
  Cast(value, activationLocal, RoundMode::CAST_NONE, kFiaTile);
  Cast(sigmoid, gateLocal, RoundMode::CAST_NONE, kFiaTile);
  Duplicate(ones, 1.0f, kFiaTile);
  PipeBarrier<PIPE_V>();
  Muls(sigmoid, sigmoid, -1.0f, kFiaTile);
  PipeBarrier<PIPE_V>();
  Exp(sigmoid, sigmoid, kFiaTile);
  PipeBarrier<PIPE_V>();
  Adds(sigmoid, sigmoid, 1.0f, kFiaTile);
  PipeBarrier<PIPE_V>();
  Div(sigmoid, ones, sigmoid, kFiaTile);
  PipeBarrier<PIPE_V>();
  RoundBf16(sigmoid, gateLocal, kFiaTile);
  Mul(value, value, sigmoid, kFiaTile);
  PipeBarrier<PIPE_V>();
  Cast(activationLocal, value, RoundMode::CAST_RINT, kFiaTile);
  Fence<HardEvent::V_MTE3>();
  DataCopy(Gm<bfloat16_t>(y)[offset], activationLocal, kFiaTile);
}

extern "C" __global__ __aicore__ void qwen_c16_route(GM_ADDR logits,
                                                     GM_ADDR hidden,
                                                     GM_ADDR scales,
                                                     GM_ADDR ids,
                                                     GM_ADDR expanded,
                                                     GM_ADDR rowMap,
                                                     GM_ADDR counts,
                                                     GM_ADDR syncWorkspace,
                                                     int32_t expertStart) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int32_t token = GetBlockIdx();
  TPipe pipe;
  TBuf<TPosition::VECCALC> bfloatBuffer, floatBuffer, sortBuffer, indexBuffer,
      maskBuffer, rowsBuffer;
  TBuf<TPosition::VECCALC> syncBuffer;
  pipe.InitBuffer(bfloatBuffer, kExperts * sizeof(bfloat16_t));
  pipe.InitBuffer(floatBuffer, 3 * kExperts * sizeof(float));
  pipe.InitBuffer(sortBuffer, 3 * GetSortLen<float>(kExperts) * sizeof(float));
  pipe.InitBuffer(indexBuffer,
                  (kExperts + kRoutes + 3 * kTop) * sizeof(int32_t));
  pipe.InitBuffer(maskBuffer, 32);
  pipe.InitBuffer(rowsBuffer, kTop * kHidden * sizeof(bfloat16_t));
  pipe.InitBuffer(syncBuffer, kRouteSyncInts * sizeof(int32_t));

  auto bf = bfloatBuffer.Get<bfloat16_t>();
  auto v = floatBuffer.Get<float>();
  auto aux = v[kExperts];
  auto tmp = v[2 * kExperts];
  auto scratch = sortBuffer.Get<float>();
  auto order = indexBuffer.Get<int32_t>();
  auto allExperts = order[kExperts];
  auto localMap = order[kExperts + kRoutes];
  auto localCounts =
      order[kExperts + kRoutes + kTop].ReinterpretCast<int64_t>();

  DataCopy(bf, Gm<bfloat16_t>(logits)[token * kExperts], kExperts);
  Fence<HardEvent::MTE2_V>();
  Cast(v, bf, RoundMode::CAST_NONE, kExperts);
  PipeBarrier<PIPE_V>();
  SortDescending(v, order, scratch, kExperts);
  Fence<HardEvent::V_S>();
  Adds(v, v, -v.GetValue(0), kTop);
  PipeBarrier<PIPE_V>();
  Exp(v, v, kTop);
  PipeBarrier<PIPE_V>();
  ReduceSum(aux, v, tmp, kTop);
  Fence<HardEvent::V_S>();
  Duplicate(aux, aux.GetValue(0), kTop);
  PipeBarrier<PIPE_V>();
  Div(v, v, aux, kTop);
  PipeBarrier<PIPE_V>();
  Cast(bf, v, RoundMode::CAST_RINT, kTop);
  Fence<HardEvent::V_MTE3>();
  const DataCopyExtParams scaleCopy{1, kTop * sizeof(bfloat16_t), 0, 0, 0};
  DataCopyPad(Gm<bfloat16_t>(scales)[token * kTop], bf, scaleCopy);
  DataCopy(Gm<int32_t>(ids)[token * kTop], order, kTop);

  // The caller zero-initializes this workspace and reuses it on one stream.
  // Publish the ID table before any core groups the selected routes.
  SyncAll<true>(Gm<int32_t>(syncWorkspace), syncBuffer.Get<int32_t>(), kTokens);
  DataCopy(allExperts, Gm<int32_t>(ids), kRoutes);
  Fence<HardEvent::MTE2_V>();
  Cast(v, allExperts, RoundMode::CAST_NONE, kRoutes);
  CreateVecIndex(order, 0, kRoutes);
  PipeBarrier<PIPE_V>();
  Muls(v, v, -static_cast<float>(kRoutes), kRoutes);
  Cast(aux, order, RoundMode::CAST_NONE, kRoutes);
  PipeBarrier<PIPE_V>();
  Sub(v, v, aux, kRoutes);
  PipeBarrier<PIPE_V>();
  if (expertStart != 0) {
    auto mask = maskBuffer.Get<uint8_t>();
    CompareScalar(mask,
                  v,
                  -static_cast<float>(expertStart * kRoutes),
                  CMPMODE::GT,
                  kRoutes);
    Duplicate(aux, -1.0e8f, kRoutes);
    PipeBarrier<PIPE_V>();
    Select(v, mask, aux, v, SELMODE::VSEL_TENSOR_TENSOR_MODE, kRoutes);
    PipeBarrier<PIPE_V>();
  }
  SortDescending(v, order, scratch, kRoutes);
  Fence<HardEvent::V_S>();

  const int32_t expertEnd = expertStart + kLocalExperts;
  const int32_t active =
      RouteLowerBound(v, -static_cast<float>(expertEnd * kRoutes));
  const int32_t firstExpert = expertStart + token * kTop;
  int32_t begin =
      RouteLowerBound(v, -static_cast<float>(firstExpert * kRoutes));
  for (int32_t i = 0; i < kTop; ++i) {
    const int32_t end = RouteLowerBound(
        v, -static_cast<float>((firstExpert + i + 1) * kRoutes));
    localCounts.SetValue(i, static_cast<int64_t>(end - begin));
    begin = end;
  }
  for (int32_t i = 0; i < kTop; ++i) {
    const int32_t flat = token * kTop + i;
    const int32_t expert = allExperts.GetValue(flat);
    const int32_t index =
        expert >= expertStart && expert < expertEnd
            ? RouteLowerBound(v, -static_cast<float>(expert * kRoutes + flat))
            : -1;
    localMap.SetValue(i, index);
  }
  Fence<HardEvent::S_MTE3>();
  DataCopy(Gm<int64_t>(counts)[token * kTop], localCounts, kTop);
  DataCopy(Gm<int32_t>(rowMap)[token * kTop], localMap, kTop);

  auto rows = rowsBuffer.Get<bfloat16_t>();
  const int32_t firstRow = token * kTop;
  const int32_t lastRow = firstRow + kTop < active ? firstRow + kTop : active;
  for (int32_t sorted = firstRow; sorted < lastRow; ++sorted) {
    const int32_t srcToken = order.GetValue(sorted) / kTop;
    DataCopy(rows[(sorted - firstRow) * kHidden],
             Gm<bfloat16_t>(hidden)[srcToken * kHidden],
             kHidden);
  }
  Fence<HardEvent::MTE2_MTE3>();
  if (lastRow > firstRow) {
    DataCopy(Gm<bfloat16_t>(expanded)[firstRow * kHidden],
             rows,
             (lastRow - firstRow) * kHidden);
  }
}
