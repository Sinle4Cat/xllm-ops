/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef XLLM_CATCCOS_COMM_KERNEL_P2P_ALLREDUCE_ADD_RMS_NORM_KERNEL_HPP
#define XLLM_CATCCOS_COMM_KERNEL_P2P_ALLREDUCE_ADD_RMS_NORM_KERNEL_HPP

#include <cstdint>

#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catccos_comm/arch/comm_context.hpp"
#include "catccos_comm/tile/tile_remote_mte.hpp"
#include "catccos_comm/block/block_comm_pipeline.hpp"

namespace xllm::catccos_comm::kernel {

// ============================================================================
// Layer 4 (Kernel): Fused P2P AllReduce + Add + (1+Gamma) RMSNorm Kernel
//
// Composes:
//   - Layer 1 (Arch):  CommAdapter (DirectIpcCommAdapter or ShmemCommAdapter)
//   - Layer 2 (Tile):  TileRemoteCopyAligned<Put/Get, Mte> + TileCrossRankSignal
//   - Layer 3 (Block): BlockGammaAddRmsNorm<ArchTag, kH>
//
// Latency-hiding schedule:
//   1. Issue async MTE2 loads for x + local_gen FIRST.
//   2. Execute comm.Init() (ACLSHMEM peer resolution) in parallel on Scalar
//      pipe while MTE2 is fetching x + local_gen from HBM (hides ~100% of
//      ACLSHMEM metadata lookup!).
//   3. Push local_x + signal to peer(s) immediately; overlap residual/gamma
//      load + FP32 cast + (x+res) + (gamma+1) 100% behind HCCS RTT.
//   4. Wait peer flag(s), accumulate in FP32, store residual_out overlapped
//      with IEEE-754 FP32 RMSNorm, store y_out.
// ============================================================================
template <
    class ArchTag_,
    class CommAdapter_,
    uint32_t kH_ = 2048U,
    uint32_t kMaxRowsPerCore_ = 2U>
class P2pAllreduceAddRmsNormKernel {
public:
    using ArchTag     = ArchTag_;
    using CommAdapter = CommAdapter_;
    using TilePut     = tile::TileRemoteCopyAligned<
        ArchTag, bfloat16_t, Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Mte>;
    using TileSignal  = tile::TileCrossRankSignal<ArchTag>;
    using BlockNorm   = block::BlockGammaAddRmsNorm<ArchTag, kH_>;

    static constexpr uint32_t kH                = kH_;
    static constexpr uint32_t kMaxRowsPerCore   = kMaxRowsPerCore_;
    static constexpr uint32_t kCoreSlotElems    = kMaxRowsPerCore * kH; // 4096 bf16 = 8 KB
    static constexpr uint32_t kNumSlots         = 8U;
    static constexpr uint32_t kMaxCores         = 64U;
    static constexpr uint64_t kDataElemsPerPeer =
        static_cast<uint64_t>(kNumSlots) * kMaxCores * kCoreSlotElems; // 2,097,152 bf16
    static constexpr uint64_t kDataBytesPerPeer = kDataElemsPerPeer * sizeof(bfloat16_t); // 4 MiB
    static constexpr uint64_t kFlagI64PerPeer   =
        static_cast<uint64_t>(kNumSlots) * kMaxCores * TileSignal::kFlagStrideI64; // 4096 i64 (32 KiB)
    static constexpr int32_t kMaxSpins          = 20000000;
    static constexpr int64_t kErrCommInit       = 1LL;
    static constexpr int64_t kErrBufferTooSmall = 2LL;
    static constexpr int64_t kErrWaitTimeout    = 3LL;

    struct Params {
        GM_ADDR x;
        GM_ADDR residual;
        GM_ADDR gamma;
        GM_ADDR localGen;
        GM_ADDR yOut;
        GM_ADDR residualOut;
        typename CommAdapter::Params commParams;
        uint32_t numTokens;
        uint32_t numCores;
        uint32_t maxSupportedPeers;
        float eps;
    };

    CATLASS_DEVICE
    void operator()(Params const& params)
    {
        const uint32_t cid = AscendC::GetBlockIdx();
        if (cid >= params.numCores) {
            return;
        }

        const uint32_t T      = params.numTokens;
        const uint32_t base   = T / params.numCores;
        const uint32_t rem    = T % params.numCores;
        const uint32_t rStart = cid * base + (cid < rem ? cid : rem);
        const uint32_t rCnt   = base + (cid < rem ? 1U : 0U);
        constexpr uint32_t kMaxChunks = 2U;
        if (rCnt == 0U || rCnt > kMaxRowsPerCore * kMaxChunks) {
            return;
        }
        const uint32_t rCnt0 = (rCnt <= kMaxRowsPerCore) ? rCnt : kMaxRowsPerCore;
        const uint32_t el0   = rCnt0 * kH;
        const uint32_t rCnt1 = (rCnt > kMaxRowsPerCore) ? (rCnt - kMaxRowsPerCore) : 0U;
        const uint32_t el1   = rCnt1 * kH;

        // UB allocation (109.2 KB << 192 KB; includes bResF + bAccF for rank-symmetric FP32 sum)
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bXLocBf, bPeerBf, bResBf, bGamBf, bOutBf;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bXLocF, bResF, bAccF, bTmpF, bGamF, bWorkF, bFlag, bPoll;
        pipe.InitBuffer(bXLocBf, kCoreSlotElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bPeerBf, kCoreSlotElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bResBf,  kCoreSlotElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bGamBf,  kH * sizeof(bfloat16_t));
        pipe.InitBuffer(bOutBf,  kCoreSlotElems * sizeof(bfloat16_t));
        pipe.InitBuffer(bXLocF,  kCoreSlotElems * sizeof(float));
        pipe.InitBuffer(bResF,   kCoreSlotElems * sizeof(float));
        pipe.InitBuffer(bAccF,   kCoreSlotElems * sizeof(float));
        pipe.InitBuffer(bTmpF,   kCoreSlotElems * sizeof(float));
        pipe.InitBuffer(bGamF,   kH * sizeof(float));
        pipe.InitBuffer(bWorkF,  256U * sizeof(float));
        pipe.InitBuffer(bFlag,   64U);
        pipe.InitBuffer(bPoll,   64U);

        AscendC::LocalTensor<bfloat16_t> uXLocBf = bXLocBf.Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> uPeerBf = bPeerBf.Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> uResBf  = bResBf.Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> uGamBf  = bGamBf.Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> uOutBf  = bOutBf.Get<bfloat16_t>();
        AscendC::LocalTensor<float>      uXLocF  = bXLocF.Get<float>();
        AscendC::LocalTensor<float>      uResF   = bResF.Get<float>();
        AscendC::LocalTensor<float>      uAccF   = bAccF.Get<float>();
        AscendC::LocalTensor<float>      uTmpF   = bTmpF.Get<float>();
        AscendC::LocalTensor<float>      uGamF   = bGamF.Get<float>();
        AscendC::LocalTensor<float>      uWorkF  = bWorkF.Get<float>();
        AscendC::LocalTensor<int64_t>    uFlag   = bFlag.Get<int64_t>();
        AscendC::LocalTensor<int64_t>    uPoll   = bPoll.Get<int64_t>();

        AscendC::GlobalTensor<bfloat16_t> xGm, resGm, gamGm, yOutGm, resOutGm;
        AscendC::GlobalTensor<int64_t> genGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.x));
        resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.residual));
        gamGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.gamma));
        yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.yOut));
        resOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.residualOut));
        genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.localGen));

        const uint64_t rowBase = static_cast<uint64_t>(rStart) * kH;
        const uint64_t genOff  = static_cast<uint64_t>(cid) * TileSignal::kFlagStrideI64;

        // Step 1: Launch MTE2 loads for chunk 0 x + local_gen IMMEDIATELY before scalar comm.Init()!
        AscendC::DataCopy(uXLocBf, xGm[rowBase], el0);
        AscendC::DataCopy(uFlag, genGm[genOff], TileSignal::kFlagUnitI64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

        // Overlapped on Scalar pipe while MTE2 fetches x + local_gen from HBM!
        static constexpr uint64_t kBytesPerPeer =
            kDataBytesPerPeer + kFlagI64PerPeer * sizeof(int64_t);
        CommAdapter comm;
        const bool commOk = comm.Init(params.commParams, kBytesPerPeer);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        if (!commOk || comm.GetPeerCount() > params.maxSupportedPeers) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            tileSignal_.RecordError(
                genGm, genOff, uFlag, commOk ? kErrBufferTooSmall : kErrCommInit);
            return;
        }

        const int64_t  gen  = TileSignal::NextGen(uFlag.GetValue(0));
        const uint64_t slot = static_cast<uint64_t>(gen) & static_cast<uint64_t>(kNumSlots - 1U);
        // Preserve sticky error status in uFlag[1] across queued launches; caller clears explicitly.
        uFlag.SetValue(0, gen);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);

        const uint64_t slotDataOff = (slot * kMaxCores + cid) * kCoreSlotElems;
        const uint64_t slotFlagOff = (slot * kMaxCores + cid) * TileSignal::kFlagStrideI64;

        const uint32_t peerCount         = comm.GetPeerCount();
        const uint64_t flagRegionByteOff = static_cast<uint64_t>(peerCount) * kDataBytesPerPeer;
        GM_ADDR localBase                = comm.GetLocalMem();

        AscendC::GlobalTensor<bfloat16_t> locDataGm;
        AscendC::GlobalTensor<int64_t> locFlagsGm;
        locDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localBase));
        locFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(localBase + flagRegionByteOff));

        if (rCnt1 == 0U) {
            // Single-slot zero-overhead fast path: covers T<=96 on 48-AIV (910_93) & T<=80 on 40-AIV (910B)
            const uint32_t el = el0;
            if constexpr (CommAdapter::kFixedTwoRank) {
                GM_ADDR peerBase = comm.GetFastPeer0Mem();
                AscendC::GlobalTensor<bfloat16_t> peerDataGm;
                AscendC::GlobalTensor<int64_t> peerFlagsGm;
                peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                peerFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peerBase + kDataBytesPerPeer));

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                tilePut_(peerDataGm, slotDataOff, uXLocBf, el);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::DataCopy(genGm[genOff], uFlag, TileSignal::kFlagUnitI64);
                AscendC::PipeBarrier<PIPE_MTE3>();
                tileSignal_.Publish(peerFlagsGm, slotFlagOff, uFlag);

                blockNorm_.PrepareLocalOverlap(
                    resGm, gamGm, rowBase, el, uXLocBf, uResBf, uGamBf, uXLocF, uResF, uGamF);

                if (!tileSignal_.WaitUntilGe(locFlagsGm, slotFlagOff, uPoll, gen, kMaxSpins)) {
                    tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                    return;
                }
                blockNorm_.AccumulatePeer(locDataGm, slotDataOff, el, uPeerBf, uXLocF, uTmpF);
                blockNorm_.AddTensorFp32(uXLocF, uResF, el);
                blockNorm_.StoreResidualAndRmsNorm(
                    resOutGm, yOutGm, rowBase, rCnt0, el, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                if (peerCount == 1U) {
                    GM_ADDR peerBase = comm.GetFastPeer0Mem();
                    AscendC::GlobalTensor<bfloat16_t> peerDataGm;
                    AscendC::GlobalTensor<int64_t> peerFlagsGm;
                    peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                    peerFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peerBase + kDataBytesPerPeer));

                    tilePut_(peerDataGm, slotDataOff, uXLocBf, el);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::DataCopy(genGm[genOff], uFlag, TileSignal::kFlagUnitI64);
                    AscendC::PipeBarrier<PIPE_MTE3>();
                    tileSignal_.Publish(peerFlagsGm, slotFlagOff, uFlag);

                    blockNorm_.PrepareLocalOverlap(
                        resGm, gamGm, rowBase, el, uXLocBf, uResBf, uGamBf, uXLocF, uResF, uGamF);

                    if (!tileSignal_.WaitUntilGe(locFlagsGm, slotFlagOff, uPoll, gen, kMaxSpins)) {
                        tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                        return;
                    }
                    blockNorm_.AccumulatePeer(locDataGm, slotDataOff, el, uPeerBf, uXLocF, uTmpF);
                    blockNorm_.AddTensorFp32(uXLocF, uResF, el);
                    blockNorm_.StoreResidualAndRmsNorm(
                        resOutGm, yOutGm, rowBase, rCnt0, el, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);
                } else {
                    for (uint32_t p = 0U; p < peerCount; ++p) {
                        GM_ADDR peerBase = comm.GetPeerMemBySlot(p);
                        const uint64_t dstSlot = static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                        AscendC::GlobalTensor<bfloat16_t> peerDataGm;
                        peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                        tilePut_(peerDataGm, dstSlot * kDataElemsPerPeer + slotDataOff, uXLocBf, el);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::DataCopy(genGm[genOff], uFlag, TileSignal::kFlagUnitI64);
                    AscendC::PipeBarrier<PIPE_MTE3>();
                    for (uint32_t p = 0U; p < peerCount; ++p) {
                        GM_ADDR peerBase = comm.GetPeerMemBySlot(p);
                        const uint64_t dstSlot = static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                        AscendC::GlobalTensor<int64_t> peerFlagsGm;
                        peerFlagsGm.SetGlobalBuffer(
                            reinterpret_cast<__gm__ int64_t*>(peerBase + flagRegionByteOff));
                        tileSignal_.Publish(peerFlagsGm, dstSlot * kFlagI64PerPeer + slotFlagOff, uFlag);
                    }

                    blockNorm_.PrepareLocalOverlap(
                        resGm, gamGm, rowBase, el, uXLocBf, uResBf, uGamBf, uXLocF, uResF, uGamF);

                    const uint32_t myRank = comm.GetRankIdx();
                    if (myRank == 0U) {
                        for (uint32_t p = 0U; p < peerCount; ++p) {
                            const uint64_t p64 = static_cast<uint64_t>(p);
                            if (!tileSignal_.WaitUntilGe(
                                    locFlagsGm, p64 * kFlagI64PerPeer + slotFlagOff, uPoll, gen, kMaxSpins)) {
                                tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                                return;
                            }
                            blockNorm_.AccumulatePeer(
                                locDataGm, p64 * kDataElemsPerPeer + slotDataOff, el, uPeerBf, uXLocF, uTmpF);
                        }
                        blockNorm_.AddTensorFp32(uXLocF, uResF, el);
                        blockNorm_.StoreResidualAndRmsNorm(
                            resOutGm, yOutGm, rowBase, rCnt0, el, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);
                    } else {
                        for (uint32_t p = 0U; p < myRank; ++p) {
                            const uint64_t p64 = static_cast<uint64_t>(p);
                            if (!tileSignal_.WaitUntilGe(
                                    locFlagsGm, p64 * kFlagI64PerPeer + slotFlagOff, uPoll, gen, kMaxSpins)) {
                                tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                                return;
                            }
                            if (p == 0U) {
                                blockNorm_.LoadPeerToAcc(
                                    locDataGm, p64 * kDataElemsPerPeer + slotDataOff, el, uPeerBf, uAccF);
                            } else {
                                blockNorm_.AccumulatePeer(
                                    locDataGm, p64 * kDataElemsPerPeer + slotDataOff, el, uPeerBf, uAccF, uTmpF);
                            }
                        }
                        blockNorm_.AddTensorFp32(uAccF, uXLocF, el);
                        for (uint32_t p = myRank; p < peerCount; ++p) {
                            const uint64_t p64 = static_cast<uint64_t>(p);
                            if (!tileSignal_.WaitUntilGe(
                                    locFlagsGm, p64 * kFlagI64PerPeer + slotFlagOff, uPoll, gen, kMaxSpins)) {
                                tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                                return;
                            }
                            blockNorm_.AccumulatePeer(
                                locDataGm, p64 * kDataElemsPerPeer + slotDataOff, el, uPeerBf, uAccF, uTmpF);
                        }
                        blockNorm_.AddTensorFp32(uAccF, uResF, el);
                        blockNorm_.StoreResidualAndRmsNorm(
                            resOutGm, yOutGm, rowBase, rCnt0, el, params.eps, uAccF, uTmpF, uGamF, uWorkF, uOutBf);
                    }
                }
            }
            return;
        }

        // Pipelined 2-chunk single-RTT path (rCnt in {3, 4}, covers T<=128 with unchanged 4 MiB IPC ring & 109 KB UB):
        // Push chunk 0 -> slot0 (gen0) and chunk 1 -> slot1 (gen1) back-to-back over HCCS before waiting!
        const uint64_t rowBase1     = rowBase + static_cast<uint64_t>(el0);
        const int64_t  gen1         = TileSignal::NextGen(gen);
        const uint64_t slot1        = static_cast<uint64_t>(gen1) & static_cast<uint64_t>(kNumSlots - 1U);
        const uint64_t slotDataOff1 = (slot1 * kMaxCores + cid) * kCoreSlotElems;
        const uint64_t slotFlagOff1 = (slot1 * kMaxCores + cid) * TileSignal::kFlagStrideI64;

        // Prefetch chunk 1 local x into uPeerBf while chunk 0 pushes over HCCS
        AscendC::DataCopy(uPeerBf, xGm[rowBase1], el1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(1);

        if constexpr (CommAdapter::kFixedTwoRank) {
            GM_ADDR peerBase = comm.GetFastPeer0Mem();
            AscendC::GlobalTensor<bfloat16_t> peerDataGm;
            AscendC::GlobalTensor<int64_t> peerFlagsGm;
            peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
            peerFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peerBase + kDataBytesPerPeer));

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            tilePut_(peerDataGm, slotDataOff, uXLocBf, el0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::PipeBarrier<PIPE_MTE3>();
            tileSignal_.Publish(peerFlagsGm, slotFlagOff, uFlag);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

            uFlag.SetValue(0, gen1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(1);
            tilePut_(peerDataGm, slotDataOff1, uPeerBf, el1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(1);
            AscendC::DataCopy(genGm[genOff], uFlag, TileSignal::kFlagUnitI64);
            AscendC::PipeBarrier<PIPE_MTE3>();
            tileSignal_.Publish(peerFlagsGm, slotFlagOff1, uFlag);

            // Chunk 0 overlapped local prep + wait + reduce + RMSNorm
            blockNorm_.PrepareLocalOverlap(
                resGm, gamGm, rowBase, el0, uXLocBf, uResBf, uGamBf, uXLocF, uResF, uGamF);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
            if (!tileSignal_.WaitUntilGe(locFlagsGm, slotFlagOff, uPoll, gen, kMaxSpins)) {
                tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                return;
            }
            blockNorm_.AccumulatePeer(locDataGm, slotDataOff, el0, uPeerBf, uXLocF, uTmpF);
            blockNorm_.AddTensorFp32(uXLocF, uResF, el0);
            blockNorm_.StoreResidualAndRmsNorm(
                resOutGm, yOutGm, rowBase, rCnt0, el0, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);

            // Chunk 1 local load (uGamF still holds gamma + 1.0f!) + wait (already arrived!) + reduce + RMSNorm
            AscendC::DataCopy(uXLocBf, xGm[rowBase1], el1);
            AscendC::DataCopy(uResBf, resGm[rowBase1], el1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(uXLocF, uXLocBf, AscendC::RoundMode::CAST_NONE, el1);
            AscendC::Cast(uResF, uResBf, AscendC::RoundMode::CAST_NONE, el1);
            AscendC::PipeBarrier<PIPE_V>();

            if (!tileSignal_.WaitUntilGe(locFlagsGm, slotFlagOff1, uPoll, gen1, kMaxSpins)) {
                tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                return;
            }
            blockNorm_.AccumulatePeer(locDataGm, slotDataOff1, el1, uPeerBf, uXLocF, uTmpF);
            blockNorm_.AddTensorFp32(uXLocF, uResF, el1);
            blockNorm_.StoreResidualAndRmsNorm(
                resOutGm, yOutGm, rowBase1, rCnt1, el1, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            for (uint32_t p = 0U; p < peerCount; ++p) {
                GM_ADDR peerBase = (peerCount == 1U) ? comm.GetFastPeer0Mem() : comm.GetPeerMemBySlot(p);
                const uint64_t dstSlot = (peerCount == 1U) ? 0ULL : static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                AscendC::GlobalTensor<bfloat16_t> peerDataGm;
                peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                tilePut_(peerDataGm, dstSlot * kDataElemsPerPeer + slotDataOff, uXLocBf, el0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::PipeBarrier<PIPE_MTE3>();
            for (uint32_t p = 0U; p < peerCount; ++p) {
                GM_ADDR peerBase = (peerCount == 1U) ? comm.GetFastPeer0Mem() : comm.GetPeerMemBySlot(p);
                const uint64_t dstSlot = (peerCount == 1U) ? 0ULL : static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                AscendC::GlobalTensor<int64_t> peerFlagsGm;
                peerFlagsGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int64_t*>(peerBase + flagRegionByteOff));
                tileSignal_.Publish(peerFlagsGm, dstSlot * kFlagI64PerPeer + slotFlagOff, uFlag);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

            uFlag.SetValue(0, gen1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(1);
            for (uint32_t p = 0U; p < peerCount; ++p) {
                GM_ADDR peerBase = (peerCount == 1U) ? comm.GetFastPeer0Mem() : comm.GetPeerMemBySlot(p);
                const uint64_t dstSlot = (peerCount == 1U) ? 0ULL : static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                AscendC::GlobalTensor<bfloat16_t> peerDataGm;
                peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                tilePut_(peerDataGm, dstSlot * kDataElemsPerPeer + slotDataOff1, uPeerBf, el1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(1);
            AscendC::DataCopy(genGm[genOff], uFlag, TileSignal::kFlagUnitI64);
            AscendC::PipeBarrier<PIPE_MTE3>();
            for (uint32_t p = 0U; p < peerCount; ++p) {
                GM_ADDR peerBase = (peerCount == 1U) ? comm.GetFastPeer0Mem() : comm.GetPeerMemBySlot(p);
                const uint64_t dstSlot = (peerCount == 1U) ? 0ULL : static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                AscendC::GlobalTensor<int64_t> peerFlagsGm;
                peerFlagsGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int64_t*>(peerBase + flagRegionByteOff));
                tileSignal_.Publish(peerFlagsGm, dstSlot * kFlagI64PerPeer + slotFlagOff1, uFlag);
            }

            blockNorm_.PrepareLocalOverlap(
                resGm, gamGm, rowBase, el0, uXLocBf, uResBf, uGamBf, uXLocF, uResF, uGamF);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);

            const uint32_t myRank = (peerCount == 1U) ? 0U : comm.GetRankIdx();
            for (uint32_t ch = 0U; ch < 2U; ++ch) {
                const uint64_t cRowBase  = (ch == 0U) ? rowBase : rowBase1;
                const uint32_t cRCnt     = (ch == 0U) ? rCnt0 : rCnt1;
                const uint32_t cEl       = (ch == 0U) ? el0 : el1;
                const uint64_t cDataOff  = (ch == 0U) ? slotDataOff : slotDataOff1;
                const uint64_t cFlagOff  = (ch == 0U) ? slotFlagOff : slotFlagOff1;
                const int64_t  cGen      = (ch == 0U) ? gen : gen1;
                if (ch == 1U) {
                    AscendC::DataCopy(uXLocBf, xGm[cRowBase], cEl);
                    AscendC::DataCopy(uResBf, resGm[cRowBase], cEl);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Cast(uXLocF, uXLocBf, AscendC::RoundMode::CAST_NONE, cEl);
                    AscendC::Cast(uResF, uResBf, AscendC::RoundMode::CAST_NONE, cEl);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (myRank == 0U) {
                    for (uint32_t p = 0U; p < peerCount; ++p) {
                        const uint64_t p64 = static_cast<uint64_t>(p);
                        if (!tileSignal_.WaitUntilGe(
                                locFlagsGm, p64 * kFlagI64PerPeer + cFlagOff, uPoll, cGen, kMaxSpins)) {
                            tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                            return;
                        }
                        blockNorm_.AccumulatePeer(
                            locDataGm, p64 * kDataElemsPerPeer + cDataOff, cEl, uPeerBf, uXLocF, uTmpF);
                    }
                    blockNorm_.AddTensorFp32(uXLocF, uResF, cEl);
                    blockNorm_.StoreResidualAndRmsNorm(
                        resOutGm, yOutGm, cRowBase, cRCnt, cEl, params.eps, uXLocF, uTmpF, uGamF, uWorkF, uOutBf);
                } else {
                    for (uint32_t p = 0U; p < myRank; ++p) {
                        const uint64_t p64 = static_cast<uint64_t>(p);
                        if (!tileSignal_.WaitUntilGe(
                                locFlagsGm, p64 * kFlagI64PerPeer + cFlagOff, uPoll, cGen, kMaxSpins)) {
                            tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                            return;
                        }
                        if (p == 0U) {
                            blockNorm_.LoadPeerToAcc(
                                locDataGm, p64 * kDataElemsPerPeer + cDataOff, cEl, uPeerBf, uAccF);
                        } else {
                            blockNorm_.AccumulatePeer(
                                locDataGm, p64 * kDataElemsPerPeer + cDataOff, cEl, uPeerBf, uAccF, uTmpF);
                        }
                    }
                    blockNorm_.AddTensorFp32(uAccF, uXLocF, cEl);
                    for (uint32_t p = myRank; p < peerCount; ++p) {
                        const uint64_t p64 = static_cast<uint64_t>(p);
                        if (!tileSignal_.WaitUntilGe(
                                locFlagsGm, p64 * kFlagI64PerPeer + cFlagOff, uPoll, cGen, kMaxSpins)) {
                            tileSignal_.RecordError(genGm, genOff, uFlag, kErrWaitTimeout);
                            return;
                        }
                        blockNorm_.AccumulatePeer(
                            locDataGm, p64 * kDataElemsPerPeer + cDataOff, cEl, uPeerBf, uAccF, uTmpF);
                    }
                    blockNorm_.AddTensorFp32(uAccF, uResF, cEl);
                    blockNorm_.StoreResidualAndRmsNorm(
                        resOutGm, yOutGm, cRowBase, cRCnt, cEl, params.eps, uAccF, uTmpF, uGamF, uWorkF, uOutBf);
                }
            }
        }
    }

private:
    TilePut    tilePut_;
    TileSignal tileSignal_;
    BlockNorm  blockNorm_;
};

} // namespace xllm::catccos_comm::kernel

#endif // XLLM_CATCCOS_COMM_KERNEL_P2P_ALLREDUCE_ADD_RMS_NORM_KERNEL_HPP
