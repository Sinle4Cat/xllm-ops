/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef SHARED_EXPERT_MATMUL_NZ_KERNEL_H
#define SHARED_EXPERT_MATMUL_NZ_KERNEL_H

#include "kernel_operator.h"

namespace shared_expert_matmul_nz_detail {
using namespace AscendC;

// Each AIC keeps X in L0A and writes whole N16 panels of the wide ND output.
__aicore__ inline void ComputeGateUp(GM_ADDR x,
                                     GM_ADDR weight,
                                     GM_ADDR output,
                                     uint32_t cores) {
  constexpr uint32_t kM = 16;
  constexpr uint32_t kK = 2048;
  constexpr uint32_t kN = 512;
  constexpr uint32_t kPanelN = 16;
  constexpr uint32_t kPanels = kN / kPanelN;
  constexpr uint32_t kFractals = kK / 16;
  constexpr uint32_t kAElements = kM * kK;
  constexpr uint32_t kBElements = kPanelN * kK;
  constexpr uint32_t kCElements = kM * kPanelN;
  static_assert(kK <= 4095 && kFractals <= 255,
                "Mmad K / LoadData repeat range");
  static_assert(kAElements * sizeof(bfloat16_t) == 65536, "resident full L0A");
  static_assert(kBElements * sizeof(bfloat16_t) == 65536,
                "one complete L0B panel");
  const uint32_t core = GetBlockIdx();
  if (cores == 0 || core >= cores || core >= kPanels) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::A1> a1Buffer;
  TBuf<TPosition::B1> b1Buffer;
  TBuf<TPosition::A2> a2Buffer;
  TBuf<TPosition::B2> b2Buffer;
  TBuf<TPosition::CO1> cBuffer;
  pipe.InitBuffer(a1Buffer, kAElements * sizeof(bfloat16_t));
  pipe.InitBuffer(b1Buffer, kBElements * sizeof(bfloat16_t));
  pipe.InitBuffer(a2Buffer, kAElements * sizeof(bfloat16_t));
  pipe.InitBuffer(b2Buffer, kBElements * sizeof(bfloat16_t));
  pipe.InitBuffer(cBuffer, kCElements * sizeof(float));
  auto a1 = a1Buffer.Get<bfloat16_t>();
  auto b1 = b1Buffer.Get<bfloat16_t>();
  auto a2 = a2Buffer.Get<bfloat16_t>();
  auto b2 = b2Buffer.Get<bfloat16_t>();
  auto accumulator = cBuffer.Get<float>();
  GlobalTensor<bfloat16_t> ag, bg, yg;
  ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), kAElements);
  bg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight),
                     kBElements * kPanels);
  bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
  yg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), kM * kN);

  const auto bReady =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE1>());
  const auto bFree =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_MTE2>());
  const auto abReady =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
  const auto b2Free =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
  const auto outputReady =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::M_FIX>());
  const auto outputFree =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::FIX_M>());
  SetFlag<HardEvent::MTE1_MTE2>(bFree);
  SetFlag<HardEvent::M_MTE1>(b2Free);
  SetFlag<HardEvent::FIX_M>(outputFree);

  Nd2NzParams copyA{};
  copyA.ndNum = 1;
  copyA.nValue = kM;
  copyA.dValue = kK;
  copyA.srcDValue = kK;
  copyA.dstNzC0Stride = kM;
  copyA.dstNzNStride = 1;
  DataCopy(a1, ag, copyA);

  LoadData2DParams loadA{};
  loadA.repeatTimes = kFractals;
  loadA.srcStride = 1;
  loadA.dstGap = 0;
  loadA.ifTranspose = false;
  LoadData2DParams loadB = loadA;
  loadB.ifTranspose = true;
  DataCopyParams copyB{};
  copyB.blockCount = 1;
  copyB.blockLen = kBElements * sizeof(bfloat16_t) / 32;
  MmadParams multiply{};
  multiply.m = kM;
  multiply.n = kPanelN;
  multiply.k = kK;
  multiply.cmatrixInitVal = true;
  multiply.unitFlag = 0;
  FixpipeParamsV220 store{};
  store.nSize = kPanelN;
  store.mSize = kM;
  store.srcStride = kM;
  store.dstStride = kN;
  store.ndNum = 1;
  store.quantPre = QuantMode_t::F322BF16;
  store.unitFlag = 0;

  for (uint32_t panel = core; panel < kPanels; panel += cores) {
    // NZ [N1,K1,K0,N0] makes one N16 panel a contiguous 64 KiB read.
    WaitFlag<HardEvent::MTE1_MTE2>(bFree);
    DataCopy(b1, bg[panel * kBElements], copyB);
    SetFlag<HardEvent::MTE2_MTE1>(bReady);
    WaitFlag<HardEvent::MTE2_MTE1>(bReady);
    WaitFlag<HardEvent::M_MTE1>(b2Free);
    if (panel == core) {
      LoadData(a2, a1, loadA);
    }
    LoadData(b2, b1, loadB);
    SetFlag<HardEvent::MTE1_MTE2>(bFree);
    SetFlag<HardEvent::MTE1_M>(abReady);
    WaitFlag<HardEvent::MTE1_M>(abReady);
    WaitFlag<HardEvent::FIX_M>(outputFree);
    Mmad(accumulator, a2, b2, multiply);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(b2Free);
    SetFlag<HardEvent::M_FIX>(outputReady);
    WaitFlag<HardEvent::M_FIX>(outputReady);
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(
        yg[panel * kPanelN], accumulator, store);
    SetFlag<HardEvent::FIX_M>(outputFree);
  }

  WaitFlag<HardEvent::MTE1_MTE2>(bFree);
  WaitFlag<HardEvent::M_MTE1>(b2Free);
  WaitFlag<HardEvent::FIX_M>(outputFree);
  pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(bReady);
  pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(bFree);
  pipe.ReleaseEventID<HardEvent::MTE1_M>(abReady);
  pipe.ReleaseEventID<HardEvent::M_MTE1>(b2Free);
  pipe.ReleaseEventID<HardEvent::M_FIX>(outputReady);
  pipe.ReleaseEventID<HardEvent::FIX_M>(outputFree);
  pipe.Destroy();
}

// The last AIC computes the single logical column from its padded NZ panel.
__aicore__ inline void ComputeScalar(GM_ADDR x,
                                     GM_ADDR packed,
                                     GM_ADDR output,
                                     uint32_t assignedBlock) {
  constexpr uint32_t M = 16;
  constexpr uint32_t K = 2048;
  constexpr uint32_t Npad = 16;
  constexpr uint32_t LeafK = 64;
  constexpr uint32_t Banks = 2;
  constexpr uint32_t A2Bank = M * LeafK;
  constexpr uint32_t B2Bank = Npad * LeafK;
  if (GetBlockIdx() != assignedBlock) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::A1> a1Buffer;
  TBuf<TPosition::B1> b1Buffer;
  TBuf<TPosition::A2> a2Buffer;
  TBuf<TPosition::B2> b2Buffer;
  TBuf<TPosition::CO1> cBuffer;
  pipe.InitBuffer(a1Buffer, M * K * sizeof(bfloat16_t));
  pipe.InitBuffer(b1Buffer, Npad * K * sizeof(bfloat16_t));
  pipe.InitBuffer(a2Buffer, Banks * A2Bank * sizeof(bfloat16_t));
  pipe.InitBuffer(b2Buffer, Banks * B2Bank * sizeof(bfloat16_t));
  pipe.InitBuffer(cBuffer, M * Npad * sizeof(float));
  auto a1 = a1Buffer.Get<bfloat16_t>();
  auto b1 = b1Buffer.Get<bfloat16_t>();
  auto a2 = a2Buffer.Get<bfloat16_t>();
  auto b2 = b2Buffer.Get<bfloat16_t>();
  auto accumulator = cBuffer.Get<float>();
  GlobalTensor<bfloat16_t> xGm, wGm, yGm;
  xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), M * K);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed), K * Npad);
  yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), M);

  const auto copyReady =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE1>());
  const auto outputReady =
      static_cast<event_t>(pipe.AllocEventID<HardEvent::M_FIX>());
  event_t ready[Banks], free[Banks];
  for (uint32_t bank = 0; bank < Banks; ++bank) {
    ready[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
    free[bank] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
    SetFlag<HardEvent::M_MTE1>(free[bank]);
  }

  Nd2NzParams copyA{};
  copyA.ndNum = 1;
  copyA.nValue = M;
  copyA.dValue = K;
  copyA.srcDValue = K;
  copyA.dstNzC0Stride = M;
  copyA.dstNzNStride = 1;
  DataCopy(a1, xGm, copyA);
  DataCopy(b1, wGm, K * Npad);
  SetFlag<HardEvent::MTE2_MTE1>(copyReady);
  WaitFlag<HardEvent::MTE2_MTE1>(copyReady);

  LoadData2DParams loadA{};
  loadA.repeatTimes = LeafK / 16;
  loadA.srcStride = 1;
  LoadData2DParams loadB{};
  loadB.repeatTimes = 1;
  loadB.srcStride = K / 16;
  loadB.ifTranspose = true;
  for (uint32_t leaf = 0; leaf < K / LeafK; ++leaf) {
    const uint32_t bank = leaf % Banks;
    const uint32_t offsetK = leaf * LeafK;
    WaitFlag<HardEvent::M_MTE1>(free[bank]);
    auto aTile = a2[bank * A2Bank];
    auto bTile = b2[bank * B2Bank];
    LoadData(aTile, a1[offsetK * M], loadA);
#pragma unroll
    for (uint32_t ki = 0; ki < LeafK / 16; ++ki) {
      LoadData(bTile[ki * Npad * 16], b1[(offsetK + ki * 16) * Npad], loadB);
    }
    SetFlag<HardEvent::MTE1_M>(ready[bank]);
    WaitFlag<HardEvent::MTE1_M>(ready[bank]);
    MmadParams multiply{};
    multiply.m = M;
    multiply.n = 1;
    multiply.k = LeafK;
    multiply.cmatrixInitVal = leaf == 0;
    Mmad(accumulator, aTile, bTile, multiply);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(free[bank]);
  }

  SetFlag<HardEvent::M_FIX>(outputReady);
  WaitFlag<HardEvent::M_FIX>(outputReady);
  FixpipeParamsV220 store{};
  store.nSize = 1;
  store.mSize = M;
  store.srcStride = M;
  store.dstStride = 1;
  store.ndNum = 1;
  store.quantPre = QuantMode_t::F322BF16;
  // The store writes exactly 16 BF16 values directly to ND [16,1].
  Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(yGm, accumulator, store);
  PipeBarrier<PIPE_ALL>();
  for (uint32_t bank = 0; bank < Banks; ++bank) {
    WaitFlag<HardEvent::M_MTE1>(free[bank]);
    pipe.ReleaseEventID<HardEvent::MTE1_M>(ready[bank]);
    pipe.ReleaseEventID<HardEvent::M_MTE1>(free[bank]);
  }
  pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady);
  pipe.ReleaseEventID<HardEvent::M_FIX>(outputReady);
  pipe.Destroy();
}
}  // namespace shared_expert_matmul_nz_detail
#endif
