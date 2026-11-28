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

#ifndef XLLM_CATCCOS_COMM_KERNEL_P2P_ALLGATHER_DIM1_KERNEL_HPP
#define XLLM_CATCCOS_COMM_KERNEL_P2P_ALLGATHER_DIM1_KERNEL_HPP

#include <cstdint>

#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catccos/comm/comm_dispatch_policy.hpp"
#include "catccos_comm/arch/comm_context.hpp"
#include "catccos_comm/tile/tile_remote_mte.hpp"
#include "catccos_comm/block/block_comm_pipeline.hpp"

namespace xllm::catccos_comm::kernel {

// ============================================================================
// Layer 4 (Kernel): P2P AllGather along Dim1 ([T, C] -> [T, worldSize * C])
//
// Composes:
//   - Layer 1 (Arch):  CommAdapter (DirectIpcCommAdapter or ShmemCommAdapter)
//   - Layer 2 (Tile):  TileRemoteCopyAligned<Put/Get, Mte> + TileCrossRankSignal
//   - Layer 3 (Block): BlockRemoteLinearPush<AtlasCommRemoteCopy<ArchTag, 2>>
//                      + BlockDim1StridedScatter<ArchTag, bfloat16_t, 2, 32768>
//
// Latency-hiding schedule:
//   - Issue async MTE2 load of local_gen FIRST and execute comm.Init()
//     (ACLSHMEM peer resolution) in parallel on the Scalar pipe so ACLSHMEM
//     metadata lookup is completely hidden behind HBM fetch!
// ============================================================================
template <
    class ArchTag_,
    class CommAdapter_,
    uint32_t UB_STAGES_ = 2U,
    uint32_t kTileElems_ = 32768U>
class P2pAllgatherDim1Kernel {
public:
    using ArchTag        = ArchTag_;
    using CommAdapter    = CommAdapter_;
    using DispatchPolicy = Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES_, false>;
    using BlockPush      = block::BlockRemoteLinearPush<DispatchPolicy, bfloat16_t, kTileElems_>;
    using BlockScatter   = block::BlockDim1StridedScatter<ArchTag, bfloat16_t, UB_STAGES_, kTileElems_>;
    using TileSignal     = tile::TileCrossRankSignal<ArchTag>;

    static constexpr uint32_t kRingSlots        = 2U;
    static constexpr uint64_t kSlotElems        = 8388608ULL; // 16 MB bf16 per slot
    static constexpr uint64_t kRingElemsPerPeer = static_cast<uint64_t>(kRingSlots) * kSlotElems;
    static constexpr uint64_t kRingBytesPerPeer = kRingElemsPerPeer * sizeof(bfloat16_t); // 32 MiB
    static constexpr uint32_t kMaxFlagCores     = 128U;
    static constexpr uint64_t kFlagI64PerPeer   =
        static_cast<uint64_t>(kMaxFlagCores) * TileSignal::kFlagStrideI64; // 1024 i64 (8 KiB)
    static constexpr uint32_t kTileElems        = kTileElems_;
    static constexpr int32_t  kMaxSpins         = 40000000;
    static constexpr int64_t  kErrCommInit      = 1LL;
    static constexpr int64_t  kErrWorldMismatch = 2LL;
    static constexpr int64_t  kErrWaitTimeout   = 3LL;

    struct Params {
        GM_ADDR x;
        GM_ADDR localGen;
        GM_ADDR out;
        typename CommAdapter::Params commParams;
        uint32_t numRows;
        uint32_t rowCols;
        uint32_t numCores;
        uint32_t expectedWorldSize;
    };

    CATLASS_DEVICE
    void operator()(Params const& params)
    {
        const uint32_t numCores = params.numCores;
        const uint32_t cid      = AscendC::GetBlockIdx();
        if (numCores == 0U || cid >= numCores) {
            return;
        }

        const uint64_t T     = static_cast<uint64_t>(params.numRows);
        const uint64_t C     = static_cast<uint64_t>(params.rowCols);
        const uint64_t numel = T * C;

        // 16-elem (32B) aligned contiguous partition across all hardware AIVs
        const uint64_t totalChunks = numel / 16ULL;
        const uint64_t c0          = (static_cast<uint64_t>(cid) * totalChunks) / numCores;
        const uint64_t c1          = (static_cast<uint64_t>(cid + 1U) * totalChunks) / numCores;
        const uint64_t myOff       = c0 * 16ULL;
        const uint64_t myElems     = (c1 - c0) * 16ULL;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bFlag, bPoll, bPing, bPong;
        pipe.InitBuffer(bFlag, 64U);
        pipe.InitBuffer(bPoll, 64U);
        pipe.InitBuffer(bPing, kTileElems * sizeof(bfloat16_t)); // 64 KB
        pipe.InitBuffer(bPong, kTileElems * sizeof(bfloat16_t)); // 64 KB

        AscendC::LocalTensor<int64_t>    ubFlag = bFlag.Get<int64_t>();
        AscendC::LocalTensor<int64_t>    ubPoll = bPoll.Get<int64_t>();
        AscendC::LocalTensor<bfloat16_t> ub[2]  = {
            bPing.Get<bfloat16_t>(), bPong.Get<bfloat16_t>()};

        AscendC::GlobalTensor<int64_t> genGm;
        AscendC::GlobalTensor<bfloat16_t> inGm;
        genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(params.localGen));
        inGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.x));

        // Issue local_gen + tile-0 MTE2 loads IMMEDIATELY, overlapping scalar comm.Init()
        // and generation update completely behind HBM fetch!
        const uint64_t flagOff = static_cast<uint64_t>(cid) * TileSignal::kFlagStrideI64;
        const uint32_t firstN  = static_cast<uint32_t>(
            (myElems < static_cast<uint64_t>(kTileElems)) ? myElems : static_cast<uint64_t>(kTileElems));
        AscendC::DataCopy(ubFlag, genGm[flagOff], TileSignal::kFlagUnitI64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        if (firstN > 0U) {
            AscendC::DataCopy(ub[0], inGm[myOff], firstN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        }

        static constexpr uint64_t kBytesPerPeer =
            kRingBytesPerPeer + kFlagI64PerPeer * sizeof(int64_t);
        CommAdapter comm;
        const bool commOk = comm.Init(params.commParams, kBytesPerPeer);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        if (!commOk || comm.GetRankSize() != params.expectedWorldSize) {
            if (firstN > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            }
            tileSignal_.RecordError(
                genGm, flagOff, ubFlag, commOk ? kErrWorldMismatch : kErrCommInit);
            return;
        }

        const uint64_t myRank            = static_cast<uint64_t>(comm.GetRankIdx());
        const uint64_t worldSize         = static_cast<uint64_t>(comm.GetRankSize());
        const uint32_t peerCount         = comm.GetPeerCount();
        const uint64_t flagRegionByteOff = static_cast<uint64_t>(peerCount) * kRingBytesPerPeer;
        GM_ADDR localBase                = comm.GetLocalMem();

        AscendC::GlobalTensor<int64_t> locF;
        locF.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(localBase + flagRegionByteOff));

        const int64_t  gen  = TileSignal::NextGen(ubFlag.GetValue(0));
        const uint64_t slot = static_cast<uint64_t>(gen) & static_cast<uint64_t>(kRingSlots - 1U);
        // Preserve sticky error status in ubFlag[1] across queued launches; caller clears explicitly.
        ubFlag.SetValue(0, gen);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopy(genGm[flagOff], ubFlag, TileSignal::kFlagUnitI64);

        if (myElems == 0ULL) {
            AscendC::PipeBarrier<PIPE_MTE3>();
            if constexpr (CommAdapter::kFixedTwoRank) {
                AscendC::GlobalTensor<int64_t> peerF;
                peerF.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int64_t*>(comm.GetFastPeer0Mem() + kRingBytesPerPeer));
                tileSignal_.Publish(peerF, flagOff, ubFlag);
                if (!tileSignal_.WaitUntilGe(locF, flagOff, ubPoll, gen, kMaxSpins)) {
                    tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                    return;
                }
            } else if (peerCount == 1U) {
                AscendC::GlobalTensor<int64_t> peerF;
                peerF.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int64_t*>(comm.GetFastPeer0Mem() + kRingBytesPerPeer));
                tileSignal_.Publish(peerF, flagOff, ubFlag);
                if (!tileSignal_.WaitUntilGe(locF, flagOff, ubPoll, gen, kMaxSpins)) {
                    tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                    return;
                }
            } else {
                for (uint32_t p = 0U; p < peerCount; ++p) {
                    const uint64_t dstSlot = static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                    AscendC::GlobalTensor<int64_t> peerF;
                    peerF.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int64_t*>(comm.GetPeerMemBySlot(p) + flagRegionByteOff));
                    tileSignal_.Publish(peerF, dstSlot * kFlagI64PerPeer + flagOff, ubFlag);
                }
                for (uint32_t p = 0U; p < peerCount; ++p) {
                    const uint64_t p64 = static_cast<uint64_t>(p);
                    if (!tileSignal_.WaitUntilGe(locF, p64 * kFlagI64PerPeer + flagOff, ubPoll, gen, kMaxSpins)) {
                        tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                        return;
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        AscendC::GlobalTensor<bfloat16_t> outGm, locR;
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.out));
        locR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localBase));

        const uint64_t ringBase  = slot * kSlotElems + myOff;
        const uint64_t outRowStr = worldSize * C;
        const uint64_t myColOff  = myRank * C;

        if constexpr (CommAdapter::kFixedTwoRank) {
            GM_ADDR peerBase = comm.GetFastPeer0Mem();
            AscendC::GlobalTensor<bfloat16_t> peerR;
            AscendC::GlobalTensor<int64_t> peerF;
            peerR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
            peerF.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peerBase + kRingBytesPerPeer));

            blockPush_.PushSinglePeerPrefetched(inGm, myOff, peerR, ringBase, myElems, firstN, ub);
            AscendC::PipeBarrier<PIPE_MTE3>();
            tileSignal_.Publish(peerF, flagOff, ubFlag);

            blockScatter_(inGm, myOff, outGm, myOff, myElems, C, outRowStr, myColOff, ub);

            if (!tileSignal_.WaitUntilGe(locF, flagOff, ubPoll, gen, kMaxSpins)) {
                tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                return;
            }

            const uint64_t peerColOff = (1ULL - myRank) * C;
            blockScatter_(locR, ringBase, outGm, myOff, myElems, C, outRowStr, peerColOff, ub);
        } else {
            if (peerCount == 1U) {
                GM_ADDR peerBase = comm.GetFastPeer0Mem();
                AscendC::GlobalTensor<bfloat16_t> peerR;
                AscendC::GlobalTensor<int64_t> peerF;
                peerR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerBase));
                peerF.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peerBase + kRingBytesPerPeer));

                blockPush_.PushSinglePeerPrefetched(inGm, myOff, peerR, ringBase, myElems, firstN, ub);
                AscendC::PipeBarrier<PIPE_MTE3>();
                tileSignal_.Publish(peerF, flagOff, ubFlag);

                blockScatter_(inGm, myOff, outGm, myOff, myElems, C, outRowStr, myColOff, ub);

                if (!tileSignal_.WaitUntilGe(locF, flagOff, ubPoll, gen, kMaxSpins)) {
                    tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                    return;
                }

                const uint64_t peerColOff = static_cast<uint64_t>(comm.GetFastPeer0Rank()) * C;
                blockScatter_(locR, ringBase, outGm, myOff, myElems, C, outRowStr, peerColOff, ub);
            } else {
                AscendC::GlobalTensor<bfloat16_t> peerR[CommAdapter::kMaxPeers];
                uint64_t peerDstBase[CommAdapter::kMaxPeers];
                for (uint32_t p = 0U; p < peerCount; ++p) {
                    peerR[p].SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(comm.GetPeerMemBySlot(p)));
                    peerDstBase[p] =
                        static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p)) * kRingElemsPerPeer + ringBase;
                }

                blockPush_.PushMultiPeersPrefetched(
                    inGm, myOff, peerR, peerDstBase, peerCount, myElems, firstN, ub);
                AscendC::PipeBarrier<PIPE_MTE3>();
                for (uint32_t p = 0U; p < peerCount; ++p) {
                    const uint64_t dstSlot = static_cast<uint64_t>(comm.GetRecvSlotOnPeer(p));
                    AscendC::GlobalTensor<int64_t> peerF;
                    peerF.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int64_t*>(comm.GetPeerMemBySlot(p) + flagRegionByteOff));
                    tileSignal_.Publish(peerF, dstSlot * kFlagI64PerPeer + flagOff, ubFlag);
                }

                blockScatter_(inGm, myOff, outGm, myOff, myElems, C, outRowStr, myColOff, ub);

                for (uint32_t p = 0U; p < peerCount; ++p) {
                    const uint64_t p64 = static_cast<uint64_t>(p);
                    if (!tileSignal_.WaitUntilGe(
                            locF, p64 * kFlagI64PerPeer + flagOff, ubPoll, gen, kMaxSpins)) {
                        tileSignal_.RecordError(genGm, flagOff, ubFlag, kErrWaitTimeout);
                        return;
                    }
                    const uint64_t peerColOff = static_cast<uint64_t>(comm.GetPeerRank(p)) * C;
                    blockScatter_(
                        locR, p64 * kRingElemsPerPeer + ringBase, outGm, myOff, myElems, C, outRowStr,
                        peerColOff, ub);
                }
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    BlockPush    blockPush_;
    BlockScatter blockScatter_;
    TileSignal   tileSignal_;
};

} // namespace xllm::catccos_comm::kernel

#endif // XLLM_CATCCOS_COMM_KERNEL_P2P_ALLGATHER_DIM1_KERNEL_HPP
