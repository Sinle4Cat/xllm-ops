#ifndef MEGA_GDN_PAGED_DECODE_KERNEL_H_
#define MEGA_GDN_PAGED_DECODE_KERNEL_H_

// High-performance discrete-page GDN Decode / Speculative MTP Decode kernel
// for vLLM-Ascend 0.30.0 hybrid KV-cache banks (padded outer slot strides,
// global_null slot-0 skipping, 2D [B, Q] discrete SSM page table, ragged/graph-
// padded query_start_loc, persistent FLA [K, V] state layout, StaticS=8 fast paths).
//
// Assumes mega_gdn_mtp_decode_opt_kernel.h has already been included.

namespace mega_gdn_paged_opt {

using namespace mega_gdn_mtp_opt;

__aicore__ inline bool IsValidSlot(int32_t slot, int32_t stateSlots, bool globalNull) {
  return (globalNull ? (slot > 0) : (slot >= 0)) && (slot < stateSlots);
}

// Coalesced UB preload + active-batch compaction (<0.5 us vs 15 us scalar GM scan!)
// Uses kUbAcc (16 KB, completely free before Conv1d) to DMA starts, accepted, pages in 3 bursts.
__aicore__ inline int32_t CompactActiveBatchesViaUb(
    __gm__ int32_t* startsGm,
    __gm__ int32_t* acceptedGm,
    __gm__ int32_t* pagesGm,
    int32_t B,
    int32_t Q,
    int32_t stateSlots,
    bool globalNull,
    int32_t* activeBi,
    int32_t* activeQStart,
    int32_t* activeQLen,
    int32_t* activeCSlot,
    int32_t* activeAcc,
    int32_t* activeRSsm) {
  auto* startsUb = reinterpret_cast<__ubuf__ int32_t*>(kUbAcc);          // up to 65 int32 (512 B)
  auto* accUb    = reinterpret_cast<__ubuf__ int32_t*>(kUbAcc + 512);    // up to 64 int32 (512 B)
  auto* pagesUb  = reinterpret_cast<__ubuf__ int32_t*>(kUbAcc + 1024);   // up to 64*17 int32 (4352 B)
  const uint32_t stBytes = static_cast<uint32_t>((B + 1) * 4);
  const uint32_t acBytes = static_cast<uint32_t>(B * 4);
  const uint32_t pgBytes = static_cast<uint32_t>(B * Q * 4);
  copy_gm_to_ubuf_align_b32(startsUb, startsGm,   0, 1, stBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(accUb,    acceptedGm, 0, 1, acBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(pagesUb,  pagesGm,    0, 1, pgBytes, 0, 0, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

  int32_t activeB = 0;
  for (int32_t bIdx = 0; bIdx < B; ++bIdx) {
    const int32_t qs = startsUb[bIdx];
    const int32_t ql = startsUb[bIdx + 1] - qs;
    if (ql <= 0 || ql > Q) continue;
    const int32_t cs = pagesUb[bIdx * Q + 0];
    const int32_t ac = accUb[bIdx];
    if (!IsValidSlot(cs, stateSlots, globalNull) || ac < 1 || ac > Q) continue;
    const int32_t rs = pagesUb[bIdx * Q + (ac - 1)];
    if (!IsValidSlot(rs, stateSlots, globalNull)) continue;
    activeBi[activeB]     = bIdx;
    activeQStart[activeB] = qs;
    activeQLen[activeB]   = ql;
    activeCSlot[activeB]  = cs;
    activeAcc[activeB]    = ac;
    activeRSsm[activeB]   = rs;
    ++activeB;
  }
  set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
  return activeB;
}

// Compute GDN gates (decay = exp(g_fp32), beta = sigmoid(b_fp32)) via pure-FP32
// compensated log1p softplus without BF16 round-trips.
__aicore__ inline void ComputeGates64PagedToRegs(int32_t N,
                                                 float* decayReg,
                                                 float* betaReg) {
  ComputeGates64MtpToRegs(N, decayReg, betaReg);
}

__aicore__ inline void PrecomputeGatesPagedViaMte2(
    int32_t headCount,
    int32_t NV,
    const int32_t* headQStart,
    const int32_t* headQLen,
    const int32_t* headHv,
    const int32_t* headGateOff,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* bGm,
    float* decayOut,
    float* betaOut) {
  auto* aUb       = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
  auto* bUb       = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 2304);
  auto* aPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAPackBf16);
  auto* bPackBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBPackBf16);
  auto* expAPack  = reinterpret_cast<__ubuf__ float*>(kUbExpAPack);
  auto* dtPack    = reinterpret_cast<__ubuf__ float*>(kUbDtPack);
  auto* expALog   = reinterpret_cast<__ubuf__ float*>(kUbExpALog);
  auto* dtBias    = reinterpret_cast<__ubuf__ float*>(kUbDtBias);

  int32_t loadedStart = -1;
  int32_t loadedLen = 0;

  int32_t hi = 0;
  while (hi < headCount) {
    int32_t p = 0;
    const int32_t outBase = headGateOff[hi];
    while (hi < headCount && p + headQLen[hi] <= 64) {
      const int32_t qStart = headQStart[hi];
      const int32_t qLen   = headQLen[hi];
      const int32_t hv     = headHv[hi];
      if (qStart != loadedStart || qLen != loadedLen) {
        const int64_t elemStart = static_cast<int64_t>(qStart) * NV;
        const uint32_t copyBytes = static_cast<uint32_t>(qLen * NV * 2);
        copy_gm_to_ubuf_align_b16(aUb, aGm + elemStart, 0, 1, copyBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b16(bUb, bGm + elemStart, 0, 1, copyBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        loadedStart = qStart;
        loadedLen = qLen;
      }
      const float expAVal = expALog[hv];
      const float dtVal   = dtBias[hv];
      for (int32_t t = 0; t < qLen; ++t) {
        const int32_t off = t * NV + hv;
        aPackBf16[p] = aUb[off];
        bPackBf16[p] = bUb[off];
        expAPack[p]  = expAVal;
        dtPack[p]    = dtVal;
        ++p;
      }
      ++hi;
    }
    if (p > 0) {
      ComputeGates64PagedToRegs(p, decayOut + outBase, betaOut + outBase);
    }
  }
}

// Unpack 16384 StateT (half/bfloat16_t) from hBuf[32KB..64KB) -> hBuf[0..64KB) FP32 in-place
// with an explicit pipe_barrier(PIPE_V) between the two vconv passes.
template <typename StateT>
__aicore__ inline void UnpackPagedState16KInPlace(__ubuf__ float* hBuf, __ubuf__ float* accBuf) {
  if constexpr (!IsSameType<StateT, float>::value) {
    auto* src16  = reinterpret_cast<__ubuf__ StateT*>(hBuf) + kSsmElems;
    auto* accU16 = reinterpret_cast<__ubuf__ uint16_t*>(accBuf);
    auto* hiU16  = reinterpret_cast<__ubuf__ uint16_t*>(src16 + 8192);
    vor(accU16, hiU16, hiU16, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (IsSameType<StateT, bfloat16_t>::value) {
      vconv_bf162f32(hBuf, src16, 128, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vconv_bf162f32(hBuf + 8192, reinterpret_cast<__ubuf__ bfloat16_t*>(accBuf), 128, 1, 1, 8, 4);
    } else {
      vconv_f162f32(hBuf, src16, 128, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      vconv_f162f32(hBuf + 8192, reinterpret_cast<__ubuf__ half*>(accBuf), 128, 1, 1, 8, 4);
    }
    pipe_barrier(PIPE_V);
  }
}

// ============================================================================
// Deadlock-Free Discrete-Page Recurrent Engine (FP32 / FP16 / BF16 state, FLA [K, V] layout)
// Tracks per-buffer MTE3->V and MTE3->MTE2 flags explicitly so arbitrary qLen
// (1..17) and arbitrary valid/invalid discrete page slots are 100% hazard-free.
// ============================================================================
template <bool Fla, typename StateT = float>
__aicore__ inline int32_t RunPagedHeadRecurrent(
    int32_t qLen,
    int32_t initBuf,
    bool mte3ToV[2],
    bool mte3ToMte2[2],
    bool hasNextHead,
    __gm__ StateT* nextHInitGm,
    __ubuf__ float* qBaseFp32,
    __ubuf__ float* kBaseFp32,
    __ubuf__ bfloat16_t* vBaseBf16,
    const float* headDecay,
    const float* headBeta,
    __gm__ StateT* ssmStateOutGm,
    int64_t ssmSlotStride,
    int64_t headElemOffset,
    const int32_t* writeSlots,
    int32_t stateSlots,
    bool globalNull) {
  auto* h0      = reinterpret_cast<__ubuf__ float*>(kUbH0);
  auto* h1      = reinterpret_cast<__ubuf__ float*>(kUbH1);
  auto* deltaH0 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH0);
  auto* deltaH1 = reinterpret_cast<__ubuf__ float*>(kUbDeltaH1);
  auto* accBuf  = reinterpret_cast<__ubuf__ float*>(kUbAcc);
  auto* predBuf = reinterpret_cast<__ubuf__ float*>(kUbPred);
  auto* brcVec  = reinterpret_cast<__ubuf__ float*>(kUbBrcVec);
  auto* roCache = reinterpret_cast<__ubuf__ float*>(kUbRoCache);

  for (int32_t t = 0; t < qLen; ++t) {
    const int32_t srcBuf = initBuf ^ (t & 1);
    const int32_t dstBuf = srcBuf ^ 1;
    const event_t srcEv  = (srcBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t dstEv  = (dstBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    __ubuf__ float* hSrc     = (srcBuf == 0) ? h0 : h1;
    __ubuf__ float* hDst     = (dstBuf == 0) ? h0 : h1;
    __ubuf__ float* deltaBuf = (dstBuf == 0) ? deltaH0 : deltaH1;

    __ubuf__ float* qRow          = qBaseFp32 + t * kHeadDim;
    __ubuf__ float* kRow          = kBaseFp32 + t * kHeadDim;
    __ubuf__ bfloat16_t* vBf16Row = vBaseBf16 + t * kHeadDim;
    __ubuf__ float* roRow         = roCache   + t * kHeadDim;
    float decayVal = headDecay[t];
    float betaVal  = headBeta[t];

    if (t == 0) {
      wait_flag(PIPE_MTE2, PIPE_V, srcEv);
      if constexpr (!IsSameType<StateT, float>::value) {
        if (mte3ToV[srcBuf]) {
          wait_flag(PIPE_MTE3, PIPE_V, srcEv);
          mte3ToV[srcBuf] = false;
        }
        UnpackPagedState16KInPlace<StateT>(hSrc, accBuf);
      }
    }

    // Step 1: pred = hSrc^T * k_t (hDst MTE3 keeps draining in parallel!)
    if constexpr (Fla) {
      Broadcast128(brcVec, kRow);
    }
    vconv_bf162f32(deltaBuf, vBf16Row, 2, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    MatVec128<Fla>(predBuf, hSrc, kRow, brcVec, accBuf);

    // Step 2: delta = (v_t - decay * pred) * beta
    float negDecay = -decayVal;
    vaxpy(deltaBuf, predBuf, negDecay, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(deltaBuf, deltaBuf, betaVal, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // Step 3: Deferred MTE3 wait right before writing hDst
    if (mte3ToV[dstBuf]) {
      wait_flag(PIPE_MTE3, PIPE_V, dstEv);
      mte3ToV[dstBuf] = false;
    }

    // Step 4: hDst = k_t * delta^T + decay * hSrc, overlapped with Broadcast128(q)
    if constexpr (Fla) {
      vmul(hDst,      deltaBuf,      brcVec, 128, 1, 1, 0, 16, 0, 1);
      vmul(hDst + 64, deltaBuf + 64, brcVec, 128, 1, 1, 0, 16, 0, 1);
      pipe_barrier(PIPE_V);
      vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
      vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
      Broadcast128(brcVec, qRow);
      pipe_barrier(PIPE_V);
    } else {
      Broadcast128(brcVec, deltaBuf);
      pipe_barrier(PIPE_V);
      vmul(hDst,      kRow,      brcVec, 128, 1, 1, 0, 16, 0, 1);
      vmul(hDst + 64, kRow + 64, brcVec, 128, 1, 1, 0, 16, 0, 1);
      pipe_barrier(PIPE_V);
      vaxpy(hDst,        hSrc,        decayVal, 128, 1, 1, 8, 8);
      vaxpy(hDst + 8192, hSrc + 8192, decayVal, 128, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    }

    const bool isLast    = (t == qLen - 1);
    const bool isSecLast = (t == qLen - 2);
    const int32_t wSlot  = writeSlots[t];

    if constexpr (IsSameType<StateT, float>::value) {
      // Prefetch next head's H_init into dead hSrc on the last token!
      if (isLast && hasNextHead) {
        set_flag(PIPE_V, PIPE_MTE2, srcEv);
        wait_flag(PIPE_V, PIPE_MTE2, srcEv);
        if (mte3ToMte2[srcBuf]) {
          wait_flag(PIPE_MTE3, PIPE_MTE2, srcEv);
          mte3ToMte2[srcBuf] = false;
        }
        LoadState16K<StateT>(hSrc, nextHInitGm);
        set_flag(PIPE_MTE2, PIPE_V, srcEv);
      }

      // Step 5: Stream hDst checkpoint directly to discrete page slot writeSlots[t]
      if (IsValidSlot(wSlot, stateSlots, globalNull)) {
        __gm__ float* dstGm = ssmStateOutGm + static_cast<int64_t>(wSlot) * ssmSlotStride + headElemOffset;
        set_flag(PIPE_V, PIPE_MTE3, dstEv);
        wait_flag(PIPE_V, PIPE_MTE3, dstEv);
        copy_ubuf_to_gm(dstGm, hDst, 0, 1, 2048, 0, 0);
        if (isSecLast && hasNextHead) {
          set_flag(PIPE_MTE3, PIPE_MTE2, dstEv);
          mte3ToMte2[dstBuf] = true;
        } else {
          set_flag(PIPE_MTE3, PIPE_V, dstEv);
          mte3ToV[dstBuf] = true;
        }
      }
    } else {
      // Step 5 (low-prec BF16/FP16 ZERO-STALL async pipeline!):
      // hSrc is dead for PIPE_V (and mte3ToV[srcBuf] is guaranteed false).
      // Cast FP32 hDst -> hSrc[0..32KB) and issue coalesced 32 KB async MTE3 store;
      // on last token with hasNextHead, MTE2 loads next head into DISJOINT hSrc[32KB..64KB)
      // in parallel with both MTE3 (hSrc[0..32KB)) and Step 6 Readout (hDst)!
      if (IsValidSlot(wSlot, stateSlots, globalNull)) {
        auto* out16 = reinterpret_cast<__ubuf__ StateT*>(hSrc);
        CastFp32ToState16K<StateT>(out16, hDst);
        __gm__ StateT* dstGm = ssmStateOutGm + static_cast<int64_t>(wSlot) * ssmSlotStride + headElemOffset;
        set_flag(PIPE_V, PIPE_MTE3, srcEv);
        wait_flag(PIPE_V, PIPE_MTE3, srcEv);
        copy_ubuf_to_gm(dstGm, out16, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, srcEv);
        mte3ToV[srcBuf] = true;
      }

      if (isLast && hasNextHead) {
        set_flag(PIPE_V, PIPE_MTE2, srcEv);
        wait_flag(PIPE_V, PIPE_MTE2, srcEv);
        LoadState16K<StateT>(hSrc, nextHInitGm);
        set_flag(PIPE_MTE2, PIPE_V, srcEv);
      }
    }

    // Step 6: Readout = hDst^T * q_t directly into FP32 roCache (overlaps with MTE3 checkpoint store!)
    MatVec128<Fla>(roRow, hDst, qRow, brcVec, accBuf);
  }

  // Next head's H_init was prefetched into the last step's srcBuf = initBuf ^ ((qLen - 1) & 1).
  return initBuf ^ ((qLen - 1) & 1);
}

// ============================================================================
// ENGINE 1: PAGED FUSED QK-GROUP (KERNEL_TYPE_AIV_ONLY, ZERO SyncAll, ZERO convOut GM write!)
// Primary champion for B=8, Q=8 (32 cores = 1 QK-group/core) and Q=1 ordinary decode!
// ============================================================================
template <bool Fla, int32_t StaticQ, typename StateT = float>
__aicore__ inline void RunPagedFusedQkGroup(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* pagesGm,
    __gm__ int32_t* startsGm,
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeQ,
    int32_t NK,
    int32_t NV,
    int64_t convSlotStride,
    int64_t ssmSlotStride,
    int32_t stateSlots,
    bool globalNull) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t Q = (StaticQ > 0) ? StaticQ : runtimeQ;
  const int32_t coreIdx = get_block_idx();
  const int32_t coreNum = get_block_num();

  // Dynamic active-batch compaction via 3 coalesced MTE2 bursts (<0.5 us)!
  int32_t activeBi[64];
  int32_t activeQStart[64];
  int32_t activeQLen[64];
  int32_t activeCSlot[64];
  int32_t activeAcc[64];
  int32_t activeRSsm[64];
  const int32_t activeB = CompactActiveBatchesViaUb(
      startsGm, acceptedGm, pagesGm, B, Q, stateSlots, globalNull,
      activeBi, activeQStart, activeQLen, activeCSlot, activeAcc, activeRSsm);
  if (activeB == 0) {
    return;
  }

  const int32_t totalGroups = activeB * NK;
  const int32_t gStart = (coreIdx * totalGroups) / coreNum;
  const int32_t gEnd   = ((coreIdx + 1) * totalGroups) / coreNum;
  if (gStart >= gEnd) {
    return;
  }

  const int32_t ratio = NV / NK;
  const int32_t tilesPerGrp = 2 + ratio;
  const int32_t rowElems = tilesPerGrp * kHeadDim;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t vWidth = NV * kHeadDim;

  const uint16_t convStrideBlk  = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t convVStrideBlk = static_cast<uint16_t>((convDim - ratio * kHeadDim) / 16);
  const uint16_t ubStrideQ      = static_cast<uint16_t>((tilesPerGrp - 1) * 8);
  const uint16_t ubStrideV      = static_cast<uint16_t>(2 * 8);
  const uint16_t zOutStrideBlk  = static_cast<uint16_t>((NV - 1) * 8);

  InitStaticParams(normWGm, aLogGm, dtBiasGm, NV);

  // Per-group streaming over [gStart, gEnd). For B=8, Q=8 on 32c, gEnd - gStart == 1!
  const bool keepAllVInUb = (Q * 1024 + ratio * Q * 256 <= kUbQkRegionSize);
  auto* qCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
  auto* kCacheFp32  = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + (keepAllVInUb ? Q * 512 : 8704));
  auto* vRegionBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(
      kUbQkRegion + (keepAllVInUb ? Q * 1024 : 17408));

  bool outStorePending = false;
  bool outStoreUsesRoCache = false;
  bool mte3ToV[2]    = {false, false};
  bool mte3ToMte2[2] = {false, false};
  int32_t curInitBuf = 0;

  for (int32_t g = gStart; g < gEnd; ++g) {
    const int32_t ab     = g / NK;
    const int32_t hk     = g % NK;
    const int32_t hv0    = hk * ratio;
    const int32_t bIdx   = activeBi[ab];
    const int32_t qStart = activeQStart[ab];
    const int32_t qLen   = activeQLen[ab];
    const int32_t cSlot  = activeCSlot[ab];
    const int32_t acc    = activeAcc[ab];
    const int32_t rSsmSlot = activeRSsm[ab];

    int32_t wSlots[kMaxS];
    for (int32_t t = 0; t < qLen; ++t) {
      wSlots[t] = pagesGm[bIdx * Q + t];
    }

    const int32_t convBuf     = curInitBuf ^ 1;
    const int32_t convBufAddr = (convBuf == 0) ? kUbH0 : kUbH1;
    const int32_t initBufAddr = (curInitBuf == 0) ? kUbH0 : kUbH1;
    const event_t initEv      = (curInitBuf == 0) ? EVENT_ID0 : EVENT_ID1;
    const event_t convEv      = (convBuf == 0) ? EVENT_ID0 : EVENT_ID1;

    // Drain any prior Vector reads on hBuf0/hBuf1 before MTE2 overwrites them for the next group!
    if (g > gStart) {
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }

    // Drain any prior MTE3 on initBuf before prefetching H_init of hv0
    if (mte3ToV[curInitBuf]) {
      wait_flag(PIPE_MTE3, PIPE_V, initEv);
      mte3ToV[curInitBuf] = false;
      set_flag(PIPE_V, PIPE_MTE2, initEv);
      wait_flag(PIPE_V, PIPE_MTE2, initEv);
    }
    if (mte3ToMte2[curInitBuf]) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, initEv);
      mte3ToMte2[curInitBuf] = false;
    }
    LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(initBufAddr),
                         ssmStateGm + static_cast<int64_t>(rSsmSlot) * ssmSlotStride +
                             static_cast<int64_t>(hv0) * kSsmElems);
    set_flag(PIPE_MTE2, PIPE_V, initEv);

    // Drain any prior MTE3 on convBuf before using it for Conv1d scratch
    if (mte3ToV[convBuf]) {
      wait_flag(PIPE_MTE3, PIPE_V, convEv);
      mte3ToV[convBuf] = false;
      set_flag(PIPE_V, PIPE_MTE2, convEv);
      wait_flag(PIPE_V, PIPE_MTE2, convEv);
    }
    if (mte3ToMte2[convBuf]) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, convEv);
      mte3ToMte2[convBuf] = false;
    }

    // UB layout inside convBuf (64 KB) + kUbAcc (16 KB) + kUbBrcVec (4 KB)
    // Fits all tilesPerGrp <= 6, qLen <= 17 with chunkS = 2!
    auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(convBufAddr);              // max 12,288 B
    auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(convBufAddr + 12288); // max 30,720 B
    auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(convBufAddr + 43008);      // max 15,360 B (chunkS=2)
    auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);              // max  6,144 B
    auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbAcc);                   // max  6,144 B
    auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc + 8192);            // max  6,144 B
    auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbBrcVec);           // max  3,072 B

    const int32_t qOff = hk * kHeadDim;
    const int32_t kOff = (NK + hk) * kHeadDim;
    const int32_t vOff = (2 * NK + hv0) * kHeadDim;

    copy_gm_to_ubuf(convWBf16 + 0,            convWGm + qOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + kHeadDim,     convWGm + kOff, 0, 4, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convWBf16 + 2 * kHeadDim, convWGm + vOff, 0, 4, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* csReadBase = convStateGm + static_cast<int64_t>(cSlot) * convSlotStride +
                                    static_cast<int64_t>(acc - 1) * convDim;
    copy_gm_to_ubuf(convInBf16 + 0,            csReadBase + qOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + kHeadDim,     csReadBase + kOff, 0, 3, 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(convInBf16 + 2 * kHeadDim, csReadBase + vOff, 0, 3, static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    __gm__ bfloat16_t* qkvBase = qkvGm + static_cast<int64_t>(qStart) * convDim;
    __ubuf__ bfloat16_t* qkvDst = convInBf16 + 3 * rowElems;
    copy_gm_to_ubuf(qkvDst + 0,            qkvBase + qOff, 0, static_cast<uint16_t>(qLen), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + kHeadDim,     qkvBase + kOff, 0, static_cast<uint16_t>(qLen), 8, convStrideBlk, ubStrideQ);
    copy_gm_to_ubuf(qkvDst + 2 * kHeadDim, qkvBase + vOff, 0, static_cast<uint16_t>(qLen), static_cast<uint16_t>(8 * ratio), convVStrideBlk, ubStrideV);

    pipe_barrier(PIPE_MTE2);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    // Write updated convState (2 + qLen rows) in parallel with Conv1d Vector math!
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    __gm__ bfloat16_t* csWriteBase = convStateOutGm + static_cast<int64_t>(cSlot) * convSlotStride;
    __ubuf__ bfloat16_t* csSrc = convInBf16 + rowElems;
    const uint16_t csWriteRows = static_cast<uint16_t>(2 + qLen);
    copy_ubuf_to_gm(csWriteBase + qOff, csSrc + 0,            0, csWriteRows, 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + kOff, csSrc + kHeadDim,     0, csWriteRows, 8, ubStrideQ, convStrideBlk);
    copy_ubuf_to_gm(csWriteBase + vOff, csSrc + 2 * kHeadDim, 0, csWriteRows, static_cast<uint16_t>(8 * ratio), ubStrideV, convVStrideBlk);
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const uint8_t wRep = static_cast<uint8_t>(4 * tilesPerGrp * 2);
    vconv_bf162f32(convWFp32, convWBf16, wRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    const uint8_t rowRep = static_cast<uint8_t>(tilesPerGrp * 2);
    constexpr int32_t kChunkS = 2;
    for (int32_t t0 = 0; t0 < qLen; t0 += kChunkS) {
      const int32_t cs = (qLen - t0 < kChunkS) ? (qLen - t0) : kChunkS;
      const uint8_t inRep  = static_cast<uint8_t>((cs + 3) * tilesPerGrp * 2);
      const uint8_t outRep = static_cast<uint8_t>(cs * tilesPerGrp * 2);

      vconv_bf162f32(convInFp32, convInBf16 + t0 * rowElems, inRep, 1, 1, 8, 4);
      pipe_barrier(PIPE_V);

      for (int32_t ct = 0; ct < cs; ++ct) {
        vmul(convAcc + ct * rowElems, convWFp32 + 0 * rowElems, convInFp32 + (ct + 0) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);
      for (int32_t ct = 0; ct < cs; ++ct) {
        vmla(convAcc + ct * rowElems, convWFp32 + 1 * rowElems, convInFp32 + (ct + 1) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);
      for (int32_t ct = 0; ct < cs; ++ct) {
        vmla(convAcc + ct * rowElems, convWFp32 + 2 * rowElems, convInFp32 + (ct + 2) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);
      for (int32_t ct = 0; ct < cs; ++ct) {
        vmla(convAcc + ct * rowElems, convWFp32 + 3 * rowElems, convInFp32 + (ct + 3) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
      }
      pipe_barrier(PIPE_V);

      vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
      vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
      vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      // Keep Q, K in pure FP32 straight from convAcc; convert V to BF16; ZERO convOut GM write!
      vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

      for (int32_t ct = 0; ct < cs; ++ct) {
        __ubuf__ float* srcAccRow = convAcc + ct * rowElems;
        __ubuf__ bfloat16_t* srcRow = convOutBf16 + ct * rowElems;
        auto* qDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(qCacheFp32 + (t0 + ct) * kHeadDim);
        auto* qSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcAccRow + 0);
        vor(qDstU16, qSrcU16, qSrcU16, 2, 1, 1, 1, 8, 8, 8);
        auto* kDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(kCacheFp32 + (t0 + ct) * kHeadDim);
        auto* kSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcAccRow + kHeadDim);
        vor(kDstU16, kSrcU16, kSrcU16, 2, 1, 1, 1, 8, 8, 8);
        if (keepAllVInUb) {
          for (int32_t lv = 0; lv < ratio; ++lv) {
            auto* vDstU16 = reinterpret_cast<__ubuf__ uint16_t*>(vRegionBf16 + (lv * qLen + t0 + ct) * kHeadDim);
            auto* vSrcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcRow + (2 + lv) * kHeadDim);
            vor(vDstU16, vSrcU16, vSrcU16, 1, 1, 1, 1, 8, 8, 8);
          }
        }
      }
      pipe_barrier(PIPE_V);
    }

    // Ensure convStateOut MTE3 finished reading convInBf16 (which lives inside convBuf) before recurrence uses convBuf!
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);
    if (keepAllVInUb && qLen == Q && Q <= 16) {
      NormalizeQkRows<false>(2 * Q, qCacheFp32, accBuf,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      vmuls(qCacheFp32, qCacheFp32, 0.0883883461356163f, static_cast<uint8_t>(2 * Q), 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    } else {
      NormalizeQkRows<true>(qLen,  qCacheFp32, accBuf,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(qLen, kCacheFp32, accBuf,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

    int32_t gQStart[4], gQLen[4], gHv[4], gOff[4];
    float gDecay[4 * kMaxS], gBeta[4 * kMaxS];
    for (int32_t lv = 0; lv < ratio; ++lv) {
      gQStart[lv] = qStart;
      gQLen[lv]   = qLen;
      gHv[lv]     = hv0 + lv;
      gOff[lv]    = lv * qLen;
    }
    PrecomputeGatesPagedViaMte2(ratio, NV, gQStart, gQLen, gHv, gOff, aGm, bGm, gDecay, gBeta);

    int32_t headInitBuf = curInitBuf;
    auto* zCache = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
    bool zWaitFree = false;

    for (int32_t lv = 0; lv < ratio; ++lv) {
      const int32_t hv = hv0 + lv;
      const bool hasNextHeadInGrp = (lv + 1 < ratio);

      if (zWaitFree) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zWaitFree = false;
      }
      copy_gm_to_ubuf(zCache,
                      zGm + static_cast<int64_t>(qStart) * vWidth + hv * kHeadDim,
                      0, static_cast<uint16_t>(qLen), 8, zOutStrideBlk, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

      __gm__ StateT* nextHInitGm = hasNextHeadInGrp
          ? (ssmStateGm + static_cast<int64_t>(rSsmSlot) * ssmSlotStride +
             static_cast<int64_t>(hv + 1) * kSsmElems)
          : nullptr;

      if (outStorePending && (qLen > 9 || outStoreUsesRoCache)) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
        outStoreUsesRoCache = false;
      }
      headInitBuf = RunPagedHeadRecurrent<Fla, StateT>(
          qLen, headInitBuf, mte3ToV, mte3ToMte2,
          hasNextHeadInGrp, nextHInitGm,
          qCacheFp32, kCacheFp32,
          vRegionBf16 + lv * qLen * kHeadDim,
          gDecay + lv * qLen, gBeta + lv * qLen,
          ssmStateOutGm, ssmSlotStride,
          static_cast<int64_t>(hv) * kSsmElems,
          wSlots, stateSlots, globalNull);

      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
        outStoreUsesRoCache = false;
      }
      BatchedRmsNormSiluMtp(qLen);
      if (hasNextHeadInGrp) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zWaitFree = true;
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(qStart) * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>((qLen <= 9) ? kUbOutCache : kUbRoCache),
                      0, static_cast<uint16_t>(qLen), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
      outStoreUsesRoCache = (qLen > 9);
    }
    curInitBuf = headInitBuf;
  }

  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  if (mte3ToV[0])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  if (mte3ToV[1])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  if (mte3ToMte2[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (mte3ToMte2[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
}

// ============================================================================
// ENGINE 2: PAGED HEAD-BALANCED (KERNEL_TYPE_MIX_AIV_1_0, 1 SyncAll)
// Primary champion for B=32, Q=8 (2k+2k C32: 40c, 10 heads/core), B=16, B=1,2,4!
// Upgrades:
//   - StaticQ=8 T=4 Ping-Pong Phase 1 Conv (zero inter-chunk stall, 4 full chunks/core at B=32!)
//   - StaticQ=8 Zero-Stall Ping-Pong Q/K/V/Z Prefetch Phase 2 (fits in 20.5KB <= 23.7KB!)
//   - Native discrete 2D [B, Q] SSM page table + padded bank strides + ragged qLen!
// ============================================================================
template <bool Fla, int32_t StaticQ, typename StateT = float>
__aicore__ inline void RunPagedHeadBalanced(
    __gm__ bfloat16_t* qkvGm,
    __gm__ bfloat16_t* zGm,
    __gm__ bfloat16_t* bGm,
    __gm__ bfloat16_t* aGm,
    __gm__ bfloat16_t* convWGm,
    __gm__ bfloat16_t* convStateGm,
    __gm__ float* aLogGm,
    __gm__ float* dtBiasGm,
    __gm__ StateT* ssmStateGm,
    __gm__ int32_t* pagesGm,
    __gm__ int32_t* startsGm,
    __gm__ int32_t* acceptedGm,
    __gm__ bfloat16_t* normWGm,
    __gm__ bfloat16_t* convOutGm,
    __gm__ bfloat16_t* convStateOutGm,
    __gm__ StateT* ssmStateOutGm,
    __gm__ bfloat16_t* outGm,
    int32_t B,
    int32_t runtimeQ,
    int32_t NK,
    int32_t NV,
    int64_t convSlotStride,
    int64_t ssmSlotStride,
    int32_t stateSlots,
    bool globalNull) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int32_t Q = (StaticQ > 0) ? StaticQ : runtimeQ;
  const int32_t coreIdx = get_block_idx();
  const int32_t coreNum = get_block_num();
  const int32_t ratio = NV / NK;
  const int32_t convDim = (2 * NK + NV) * kHeadDim;
  const int32_t convTileCount = 2 * NK + NV;
  const int32_t vWidth = NV * kHeadDim;

  const uint16_t convStrideBlk = static_cast<uint16_t>((convDim - kHeadDim) / 16);
  const uint16_t zOutStrideBlk = static_cast<uint16_t>((NV - 1) * 8);

  // Dynamic active-batch compaction via 3 coalesced MTE2 bursts (<0.5 us)!
  int32_t activeBi[64];
  int32_t activeQStart[64];
  int32_t activeQLen[64];
  int32_t activeCSlot[64];
  int32_t activeAcc[64];
  int32_t activeRSsm[64];
  const int32_t activeB = CompactActiveBatchesViaUb(
      startsGm, acceptedGm, pagesGm, B, Q, stateSlots, globalNull,
      activeBi, activeQStart, activeQLen, activeCSlot, activeAcc, activeRSsm);
  if (activeB == 0) {
    return;
  }

  // ---- PHASE 1: Ping-Pong Parallel Coalesced Conv1d (over activeB ONLY!) ----
  {
    const int32_t totalConvTasks = activeB * convTileCount;
    const int32_t cStart = (coreIdx * totalConvTasks) / coreNum;
    const int32_t cEnd   = ((coreIdx + 1) * totalConvTasks) / coreNum;

    if constexpr (StaticQ == 8) {
      // Two 32 KB ping-pong slots in hBuf0 (0 and 32768), maxT = 4, Q = 8:
      //   convW(4KB) + convIn(11KB) + convOut(8KB) = 23KB <= 32KB!
      // hBuf1 (64 KB):
      //   convWFp32(8KB) + convInFp32(22KB) + convAcc(16KB) + convTmp(16KB) = 62KB <= 64KB!
      auto* convWFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convInFp32 = reinterpret_cast<__ubuf__ float*>(kUbH1 + 8192);
      auto* convAcc    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 30720);
      auto* convTmp    = reinterpret_cast<__ubuf__ float*>(kUbH1 + 47104);

      int32_t idx = cStart;
      int32_t pp = 0;
      bool slotPending[2] = {false, false};
      while (idx < cEnd) {
        const int32_t ab = idx / convTileCount;
        const int32_t tile0 = idx % convTileCount;
        int32_t T = 1;
        while (T < 4 && (idx + T) < cEnd && ((idx + T) / convTileCount) == ab) {
          ++T;
        }
        const int32_t qStart = activeQStart[ab];
        const int32_t qLen   = activeQLen[ab];
        const int32_t cSlot  = activeCSlot[ab];
        const int32_t acc    = activeAcc[ab];

        const int32_t chOff = tile0 * kHeadDim;
        const int32_t rowElems = T * kHeadDim;
        const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
        const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

        const int32_t slotBase = kUbH0 + pp * 32768;
        auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase);
        auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 4096);
        auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(slotBase + 16384);

        if (slotPending[pp]) {
          const event_t ev = (pp == 0) ? EVENT_ID0 : EVENT_ID1;
          wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
          wait_flag(PIPE_MTE3, PIPE_V,    ev);
          slotPending[pp] = false;
        }

        const event_t ev = (pp == 0) ? EVENT_ID0 : EVENT_ID1;
        copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16,
                        convStateGm + static_cast<int64_t>(cSlot) * convSlotStride +
                            static_cast<int64_t>(acc - 1) * convDim + chOff,
                        0, 3, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                        qkvGm + static_cast<int64_t>(qStart) * convDim + chOff,
                        0, static_cast<uint16_t>(qLen), lenBlk, gmGapBlk, 0);
        pipe_barrier(PIPE_MTE2);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        set_flag(PIPE_MTE2, PIPE_V,    ev);

        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(cSlot) * convSlotStride + chOff,
                        convInBf16 + rowElems, 0, static_cast<uint16_t>(2 + qLen), lenBlk, 0, gmGapBlk);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
        const uint8_t inRep  = static_cast<uint8_t>((qLen + 3) * T * 2);
        const uint8_t rowRep = static_cast<uint8_t>(T * 2);
        const uint8_t outRep = static_cast<uint8_t>(qLen * T * 2);

        vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
        vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        for (int32_t t = 0; t < qLen; ++t) {
          vmul(convAcc + t * rowElems, convWFp32 + 0 * rowElems, convInFp32 + (t + 0) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 1 * rowElems, convInFp32 + (t + 1) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 2 * rowElems, convInFp32 + (t + 2) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 3 * rowElems, convInFp32 + (t + 3) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
        vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(qStart) * convDim + chOff,
                        convOutBf16, 0, static_cast<uint16_t>(qLen), lenBlk, 0, gmGapBlk);
        if (idx + T < cEnd) {
          pipe_barrier(PIPE_MTE3);
          set_flag(PIPE_MTE3, PIPE_MTE2, ev);
          set_flag(PIPE_MTE3, PIPE_V,    ev);
          slotPending[pp] = true;
        }
        pp ^= 1;
        idx += T;
      }
      if (slotPending[0]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID0);
      }
      if (slotPending[1]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V,    EVENT_ID1);
      }
    } else {
      auto* convWBf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0);
      auto* convWFp32   = reinterpret_cast<__ubuf__ float*>(kUbH0 + 4096);
      auto* convInBf16  = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 16384);
      auto* convInFp32  = reinterpret_cast<__ubuf__ float*>(kUbH1);
      auto* convAcc     = reinterpret_cast<__ubuf__ float*>(kUbH1 + 32768);
      auto* convTmp     = reinterpret_cast<__ubuf__ float*>(kUbAcc);
      auto* convOutBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbH0 + 49152);

      const int32_t maxT = (Q <= 4) ? 4 : ((Q <= 8) ? 2 : 1);
      int32_t idx = cStart;
      while (idx < cEnd) {
        const int32_t ab = idx / convTileCount;
        const int32_t tile0 = idx % convTileCount;
        int32_t T = 1;
        while (T < maxT && (idx + T) < cEnd && ((idx + T) / convTileCount) == ab) {
          ++T;
        }
        const int32_t qStart = activeQStart[ab];
        const int32_t qLen   = activeQLen[ab];
        const int32_t cSlot  = activeCSlot[ab];
        const int32_t acc    = activeAcc[ab];
        const int32_t chOff = tile0 * kHeadDim;
        const int32_t rowElems = T * kHeadDim;
        const uint16_t lenBlk = static_cast<uint16_t>(T * 8);
        const uint16_t gmGapBlk = static_cast<uint16_t>((convDim - T * kHeadDim) / 16);

        copy_gm_to_ubuf(convWBf16, convWGm + chOff, 0, 4, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16,
                        convStateGm + static_cast<int64_t>(cSlot) * convSlotStride +
                            static_cast<int64_t>(acc - 1) * convDim + chOff,
                        0, 3, lenBlk, gmGapBlk, 0);
        copy_gm_to_ubuf(convInBf16 + 3 * rowElems,
                        qkvGm + static_cast<int64_t>(qStart) * convDim + chOff,
                        0, static_cast<uint16_t>(qLen), lenBlk, gmGapBlk, 0);
        pipe_barrier(PIPE_MTE2);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(convStateOutGm + static_cast<int64_t>(cSlot) * convSlotStride + chOff,
                        convInBf16 + rowElems, 0, static_cast<uint16_t>(2 + qLen), lenBlk, 0, gmGapBlk);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const uint8_t wRep   = static_cast<uint8_t>(4 * T * 2);
        const uint8_t inRep  = static_cast<uint8_t>((qLen + 3) * T * 2);
        const uint8_t rowRep = static_cast<uint8_t>(T * 2);
        const uint8_t outRep = static_cast<uint8_t>(qLen * T * 2);

        vconv_bf162f32(convWFp32,  convWBf16,  wRep,  1, 1, 8, 4);
        vconv_bf162f32(convInFp32, convInBf16, inRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);

        for (int32_t t = 0; t < qLen; ++t) {
          vmul(convAcc + t * rowElems, convWFp32 + 0 * rowElems, convInFp32 + (t + 0) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 1 * rowElems, convInFp32 + (t + 1) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 2 * rowElems, convInFp32 + (t + 2) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        for (int32_t t = 0; t < qLen; ++t) {
          vmla(convAcc + t * rowElems, convWFp32 + 3 * rowElems, convInFp32 + (t + 3) * rowElems, rowRep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vmuls(convTmp, convAcc, -1.0f, outRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vexp(convTmp, convTmp, outRep, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
        vadds(convTmp, convTmp, 1.0f, outRep, 1, 1, 8, 8);  pipe_barrier(PIPE_V);
        vdiv(convAcc, convAcc, convTmp, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322bf16r(convOutBf16, convAcc, outRep, 1, 1, 4, 8); pipe_barrier(PIPE_V);

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(convOutGm + static_cast<int64_t>(qStart) * convDim + chOff,
                        convOutBf16, 0, static_cast<uint16_t>(qLen), lenBlk, 0, gmGapBlk);
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        idx += T;
      }
    }
  }

  // Overlap static params load with SyncAll barrier tail
  InitStaticParams(normWGm, aLogGm, dtBiasGm, NV);
  SyncAllAiv(14);

  const int32_t totalHeads = activeB * NV;
  const int32_t hStart = (coreIdx * totalHeads) / coreNum;
  const int32_t hEnd   = ((coreIdx + 1) * totalHeads) / coreNum;
  if (hStart >= hEnd) {
    return;
  }

  constexpr int32_t kMaxHeadsPerCore = 64;
  for (int32_t chunkStart = hStart; chunkStart < hEnd; chunkStart += kMaxHeadsPerCore) {
  const int32_t chunkEnd =
      (chunkStart + kMaxHeadsPerCore < hEnd) ? (chunkStart + kMaxHeadsPerCore) : hEnd;
  int32_t vBi[kMaxHeadsPerCore];
  int32_t vHv[kMaxHeadsPerCore];
  int32_t vHk[kMaxHeadsPerCore];
  int32_t vQStart[kMaxHeadsPerCore];
  int32_t vQLen[kMaxHeadsPerCore];
  int32_t vReadSsm[kMaxHeadsPerCore];
  int32_t vGateOff[kMaxHeadsPerCore];
  int32_t validCount = 0;
  int32_t totalGateElems = 0;

  for (int32_t hIdx = chunkStart; hIdx < chunkEnd; ++hIdx) {
    const int32_t ab     = hIdx / NV;
    const int32_t hv     = hIdx % NV;
    const int32_t bIdx   = activeBi[ab];
    const int32_t qStart = activeQStart[ab];
    const int32_t qLen   = activeQLen[ab];
    const int32_t rSsm   = activeRSsm[ab];
    vBi[validCount]      = bIdx;
    vHv[validCount]      = hv;
    vHk[validCount]      = hv / ratio;
    vQStart[validCount]  = qStart;
    vQLen[validCount]    = qLen;
    vReadSsm[validCount] = rSsm;
    vGateOff[validCount] = totalGateElems;
    totalGateElems += qLen;
    ++validCount;
  }
  if (validCount == 0) {
    pipe_barrier(PIPE_ALL);
    continue;
  }

  // Prefetch Head 0 H_init into hBuf0 immediately!
  LoadState16K<StateT>(reinterpret_cast<__ubuf__ float*>(kUbH0),
                       ssmStateGm + static_cast<int64_t>(vReadSsm[0]) * ssmSlotStride +
                           static_cast<int64_t>(vHv[0]) * kSsmElems);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

  constexpr int32_t kGateBufCap = 256;
  const bool precompAll = (totalGateElems <= kGateBufCap);
  float allDecay[kGateBufCap];
  float allBeta[kGateBufCap];
  if (precompAll) {
    PrecomputeGatesPagedViaMte2(validCount, NV, vQStart, vQLen, vHv, vGateOff, aGm, bGm, allDecay, allBeta);
  }

  bool mte3ToV[2]    = {false, false};
  bool mte3ToMte2[2] = {false, false};

  if constexpr (StaticQ == 8) {
    // =========================================================================
    // STATIC Q=8 ZERO-STALL PING-PONG Q/K/V/Z PREFETCH LOOP!
    // Layout in kUbQkRegion (23,680 B):
    //   qCacheFp32[4096] | kCacheFp32[4096] | vBuf0[2048] | vBuf1[2048] |
    //   qBf16_0[2048] | kBf16_0[2048] | qBf16_1[2048] | kBf16_1[2048] = 20,480 B <= 23,680 B!
    // Layout in kUbZCache (4,608 B):
    //   zBuf0[2048] | zBuf1[2048] = 4,096 B <= 4,608 B!
    // =========================================================================
    auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion);
    auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQkRegion + 4096);
    __ubuf__ bfloat16_t* vBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 8192),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 10240)};
    __ubuf__ bfloat16_t* qBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 12288),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 16384)};
    __ubuf__ bfloat16_t* kBf16[2] = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 14336),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbQkRegion + 18432)};
    __ubuf__ bfloat16_t* zBuf[2]  = {reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache + 2048)};
    auto* accBuf = reinterpret_cast<__ubuf__ float*>(kUbAcc);

    // Prefetch Head 0 Q, K, V, Z into slot 0 right now!
    {
      const int32_t qs0 = vQStart[0], ql0 = vQLen[0], hv0 = vHv[0], hk0 = vHk[0];
      const int64_t convOff0 = static_cast<int64_t>(qs0) * convDim;
      copy_gm_to_ubuf(qBf16[0], convOutGm + convOff0 + hk0 * kHeadDim, 0, static_cast<uint16_t>(ql0), 8, convStrideBlk, 0);
      copy_gm_to_ubuf(kBf16[0], convOutGm + convOff0 + (NK + hk0) * kHeadDim, 0, static_cast<uint16_t>(ql0), 8, convStrideBlk, 0);
      copy_gm_to_ubuf(vBuf[0],  convOutGm + convOff0 + (2 * NK + hv0) * kHeadDim, 0, static_cast<uint16_t>(ql0), 8, convStrideBlk, 0);
      copy_gm_to_ubuf(zBuf[0],  zGm + static_cast<int64_t>(qs0) * vWidth + hv0 * kHeadDim, 0, static_cast<uint16_t>(ql0), 8, zOutStrideBlk, 0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    int32_t initBuf = 0;
    int32_t cachedQkGrp = -1;
    bool outStorePending = false;

    for (int32_t k = 0; k < validCount; ++k) {
      const int32_t cur = k & 1;
      const int32_t nxt = cur ^ 1;
      const int32_t bIdx   = vBi[k];
      const int32_t hv     = vHv[k];
      const int32_t hk     = vHk[k];
      const int32_t qStart = vQStart[k];
      const int32_t qLen   = vQLen[k];
      const int32_t qkGrp  = bIdx * NK + hk;
      const bool needQk    = (qkGrp != cachedQkGrp);
      const bool hasNext   = (k + 1 < validCount);

      int32_t wSlots[8];
      for (int32_t t = 0; t < qLen; ++t) {
        wSlots[t] = pagesGm[bIdx * 8 + t];
      }

      if (cur == 0) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
      } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
      }

      if (needQk) {
        vconv_bf162f32(qCacheFp32, qBf16[cur], static_cast<uint8_t>(2 * qLen), 1, 1, 8, 4);
        vconv_bf162f32(kCacheFp32, kBf16[cur], static_cast<uint8_t>(2 * qLen), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        if (qLen == 8) {
          NormalizeQkRows<false>(16, qCacheFp32, accBuf,
                                 reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                 reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
          vmuls(qCacheFp32, qCacheFp32, 0.0883883461356163f, 16, 1, 1, 8, 8);
          pipe_barrier(PIPE_V);
        } else {
          NormalizeQkRows<true>(qLen,  qCacheFp32, accBuf,
                                reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
          NormalizeQkRows<false>(qLen, kCacheFp32, accBuf,
                                 reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                                 reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
        }
        cachedQkGrp = qkGrp;
      }

      // IMMEDIATELY prefetch head k+1's Q/K/V/Z into slot nxt IN PARALLEL with head k's recurrence!
      if (hasNext) {
        if (k >= 1) {
          if (nxt == 0) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
          } else {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
          }
        }
        const int32_t nb = vBi[k + 1], nqs = vQStart[k + 1], nql = vQLen[k + 1];
        const int32_t nhv = vHv[k + 1], nhk = vHk[k + 1];
        const int32_t nGrp = nb * NK + nhk;
        const int64_t nConvOff = static_cast<int64_t>(nqs) * convDim;
        if (nGrp != qkGrp) {
          copy_gm_to_ubuf(qBf16[nxt], convOutGm + nConvOff + nhk * kHeadDim, 0, static_cast<uint16_t>(nql), 8, convStrideBlk, 0);
          copy_gm_to_ubuf(kBf16[nxt], convOutGm + nConvOff + (NK + nhk) * kHeadDim, 0, static_cast<uint16_t>(nql), 8, convStrideBlk, 0);
        }
        copy_gm_to_ubuf(vBuf[nxt], convOutGm + nConvOff + (2 * NK + nhv) * kHeadDim, 0, static_cast<uint16_t>(nql), 8, convStrideBlk, 0);
        copy_gm_to_ubuf(zBuf[nxt], zGm + static_cast<int64_t>(nqs) * vWidth + nhv * kHeadDim, 0, static_cast<uint16_t>(nql), 8, zOutStrideBlk, 0);
        if (nxt == 0) {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        } else {
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
      }

      float localDecay[8], localBeta[8];
      const float* decPtr = precompAll ? (allDecay + vGateOff[k]) : localDecay;
      const float* betPtr = precompAll ? (allBeta  + vGateOff[k]) : localBeta;
      if (!precompAll) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        int32_t oneQs[1] = {qStart}, oneQl[1] = {qLen}, oneHv[1] = {hv}, oneOff[1] = {0};
        PrecomputeGatesPagedViaMte2(1, NV, oneQs, oneQl, oneHv, oneOff, aGm, bGm, localDecay, localBeta);
      }

      __gm__ StateT* nextHInitGm = hasNext
          ? (ssmStateGm + static_cast<int64_t>(vReadSsm[k + 1]) * ssmSlotStride +
             static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
          : nullptr;

      initBuf = RunPagedHeadRecurrent<Fla, StateT>(
          qLen, initBuf, mte3ToV, mte3ToMte2,
          hasNext, nextHInitGm,
          qCacheFp32, kCacheFp32, vBuf[cur],
          decPtr, betPtr,
          ssmStateOutGm, ssmSlotStride,
          static_cast<int64_t>(hv) * kSsmElems,
          wSlots, stateSlots, globalNull);

      if (outStorePending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        outStorePending = false;
      }
      BatchedRmsNormSiluMtp(qLen, zBuf[cur]);
      if (k + 2 < validCount) {
        if (cur == 0) {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        } else {
          set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        }
      }
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
      copy_ubuf_to_gm(outGm + static_cast<int64_t>(qStart) * vWidth + hv * kHeadDim,
                      reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutCache),
                      0, static_cast<uint16_t>(qLen), 8, 0, zOutStrideBlk);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = true;
    }

    if (outStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
    if (mte3ToV[0])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (mte3ToV[1])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    if (mte3ToMte2[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (mte3ToMte2[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    pipe_barrier(PIPE_ALL);
    continue;
  }

  // General dynamic-Q Phase 2
  auto* qCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbQDyn);
  auto* kCacheFp32 = reinterpret_cast<__ubuf__ float*>(kUbKDyn);
  auto* vCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbVDyn);
  auto* zCacheBf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbZCache);
  auto* accBuf     = reinterpret_cast<__ubuf__ float*>(kUbAcc);

  int32_t initBuf = 0;
  int32_t cachedQkGrp = -1;
  bool outStorePending = false;
  bool outStoreUsesRoCache = false;
  bool zvWaitFree = false;

  for (int32_t k = 0; k < validCount; ++k) {
    const int32_t bIdx   = vBi[k];
    const int32_t hv     = vHv[k];
    const int32_t hk     = vHk[k];
    const int32_t qStart = vQStart[k];
    const int32_t qLen   = vQLen[k];
    const int32_t qkGrp  = bIdx * NK + hk;
    const bool needQk    = (qkGrp != cachedQkGrp);
    const bool hasNext   = (k + 1 < validCount);

    int32_t wSlots[kMaxS];
    for (int32_t t = 0; t < qLen; ++t) {
      wSlots[t] = pagesGm[bIdx * Q + t];
    }

    float localDecay[kMaxS];
    float localBeta[kMaxS];
    if (!precompAll) {
      if (zvWaitFree) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        zvWaitFree = false;
      }
      int32_t oneQs[1] = {qStart}, oneQl[1] = {qLen}, oneHv[1] = {hv}, oneOff[1] = {0};
      PrecomputeGatesPagedViaMte2(1, NV, oneQs, oneQl, oneHv, oneOff, aGm, bGm, localDecay, localBeta);
    }

    if (zvWaitFree) {
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      zvWaitFree = false;
    }

    const int64_t convOff = static_cast<int64_t>(qStart) * convDim;
    if (needQk) {
      auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
      copy_gm_to_ubuf(qBf16Tmp, convOutGm + convOff + hk * kHeadDim,
                      0, static_cast<uint16_t>(qLen), 8, convStrideBlk, 0);
      copy_gm_to_ubuf(kBf16Tmp, convOutGm + convOff + (NK + hk) * kHeadDim,
                      0, static_cast<uint16_t>(qLen), 8, convStrideBlk, 0);
    }
    copy_gm_to_ubuf(vCacheBf16, convOutGm + convOff + (2 * NK + hv) * kHeadDim,
                    0, static_cast<uint16_t>(qLen), 8, convStrideBlk, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    copy_gm_to_ubuf(zCacheBf16, zGm + static_cast<int64_t>(qStart) * vWidth + hv * kHeadDim,
                    0, static_cast<uint16_t>(qLen), 8, zOutStrideBlk, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (needQk) {
      auto* qBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc);
      auto* kBf16Tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbAcc + 4608);
      vconv_bf162f32(qCacheFp32, qBf16Tmp, static_cast<uint8_t>(2 * qLen), 1, 1, 8, 4);
      vconv_bf162f32(kCacheFp32, kBf16Tmp, static_cast<uint8_t>(2 * qLen), 1, 1, 8, 4);
      pipe_barrier(PIPE_V);
      NormalizeQkRows<true>(qLen,  qCacheFp32, accBuf,
                            reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                            reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      NormalizeQkRows<false>(qLen, kCacheFp32, accBuf,
                             reinterpret_cast<__ubuf__ float*>(kUbRmsSum),
                             reinterpret_cast<__ubuf__ float*>(kUbBrcRms));
      cachedQkGrp = qkGrp;
    }

    __gm__ StateT* nextHInitGm = hasNext
        ? (ssmStateGm + static_cast<int64_t>(vReadSsm[k + 1]) * ssmSlotStride +
           static_cast<int64_t>(vHv[k + 1]) * kSsmElems)
        : nullptr;

    if (outStorePending && (qLen > 9 || outStoreUsesRoCache)) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = false;
      outStoreUsesRoCache = false;
    }
    initBuf = RunPagedHeadRecurrent<Fla, StateT>(
        qLen, initBuf, mte3ToV, mte3ToMte2,
        hasNext, nextHInitGm,
        qCacheFp32, kCacheFp32, vCacheBf16,
        precompAll ? (allDecay + vGateOff[k]) : localDecay,
        precompAll ? (allBeta  + vGateOff[k]) : localBeta,
        ssmStateOutGm, ssmSlotStride,
        static_cast<int64_t>(hv) * kSsmElems,
        wSlots, stateSlots, globalNull);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    if (outStorePending) {
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      outStorePending = false;
      outStoreUsesRoCache = false;
    }
    BatchedRmsNormSiluMtp(qLen);
    if (hasNext) {
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
      zvWaitFree = true;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outGm + static_cast<int64_t>(qStart) * vWidth + hv * kHeadDim,
                    reinterpret_cast<__ubuf__ bfloat16_t*>((qLen <= 9) ? kUbOutCache : kUbRoCache),
                    0, static_cast<uint16_t>(qLen), 8, 0, zOutStrideBlk);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    outStorePending = true;
    outStoreUsesRoCache = (qLen > 9);
  }

  if (outStorePending) {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  }
  if (mte3ToV[0])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  if (mte3ToV[1])    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  if (mte3ToMte2[0]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (mte3ToMte2[1]) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  }  // chunkStart
}

}  // namespace mega_gdn_paged_opt

#endif  // MEGA_GDN_PAGED_DECODE_KERNEL_H_
