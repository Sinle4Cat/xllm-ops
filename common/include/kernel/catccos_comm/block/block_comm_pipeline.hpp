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

#ifndef XLLM_CATCCOS_COMM_BLOCK_BLOCK_COMM_PIPELINE_HPP
#define XLLM_CATCCOS_COMM_BLOCK_BLOCK_COMM_PIPELINE_HPP

#include <cstdint>

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catccos/comm/comm_dispatch_policy.hpp"
#include "catccos_comm/tile/tile_remote_mte.hpp"

namespace xllm::catccos_comm::block {

// ============================================================================
// Layer 3 (Block): Double-Buffered Remote Linear Push Block
//
// Dispatched via official Catccos::Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES>.
// Streams contiguous chunks from local GM through UB ping-pong stages to one
// or multiple peer symmetric ring buffers over HCCS. In multi-rank mode, each
// local tile is fetched once from HBM and broadcast to all peers from UB.
// ============================================================================
template <class DispatchPolicy_, class ElementT_, uint32_t kTileElems_>
class BlockRemoteLinearPush {
    static_assert(DEPENDENT_FALSE<DispatchPolicy_>, "Unsupported BlockRemoteLinearPush policy.");
};

template <class ArchTag_, uint32_t UB_STAGES_, class ElementT_, uint32_t kTileElems_>
class BlockRemoteLinearPush<
    Catccos::Comm::AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, false>,
    ElementT_,
    kTileElems_> {
public:
    using DispatchPolicy = Catccos::Comm::AtlasCommRemoteCopy<ArchTag_, UB_STAGES_, false>;
    using ArchTag = ArchTag_;
    using Element = ElementT_;
    static constexpr uint32_t kUbStages  = UB_STAGES_;
    static constexpr uint32_t kTileElems = kTileElems_;
    static_assert(kUbStages == 2U, "Double-buffered pipeline expects UB_STAGES == 2.");

    using TileGet = tile::TileRemoteCopyAligned<
        ArchTag, Element, Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
    using TilePut = tile::TileRemoteCopyAligned<
        ArchTag, Element, Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Mte>;

    // Single-peer path with tile-0 already prefetched into ub[0] (MTE2_MTE3 event 0 set).
    // Hides comm.Init() + generation update completely behind the first HBM fetch.
    CATLASS_DEVICE
    void PushSinglePeerPrefetched(
        AscendC::GlobalTensor<Element> const& inGm,
        uint64_t srcBase,
        AscendC::GlobalTensor<Element> const& peerRingGm,
        uint64_t dstBase,
        uint64_t numElems,
        uint32_t firstElems,
        AscendC::LocalTensor<Element> ub[2]) const
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        tilePut_(peerRingGm, dstBase, ub[0], firstElems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);

        uint32_t step = 1U;
        for (uint64_t pos = static_cast<uint64_t>(firstElems); pos < numElems; pos += kTileElems, ++step) {
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            const uint32_t n  = static_cast<uint32_t>(
                (pos + kTileElems <= numElems) ? kTileElems : (numElems - pos));
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            tileGet_(ub[s], inGm, srcBase + pos, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            tilePut_(peerRingGm, dstBase + pos, ub[s], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }

    // Multi-peer broadcast path with tile-0 prefetched into ub[0] (MTE2_MTE3 event 0 set).
    template <uint32_t kMaxPeers>
    CATLASS_DEVICE
    void PushMultiPeersPrefetched(
        AscendC::GlobalTensor<Element> const& inGm,
        uint64_t srcBase,
        AscendC::GlobalTensor<Element> const (&peerRingGm)[kMaxPeers],
        uint64_t const (&dstBase)[kMaxPeers],
        uint32_t peerCount,
        uint64_t numElems,
        uint32_t firstElems,
        AscendC::LocalTensor<Element> ub[2]) const
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        for (uint32_t p = 0U; p < peerCount; ++p) {
            tilePut_(peerRingGm[p], dstBase[p], ub[0], firstElems);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);

        uint32_t step = 1U;
        for (uint64_t pos = static_cast<uint64_t>(firstElems); pos < numElems; pos += kTileElems, ++step) {
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            const uint32_t n  = static_cast<uint32_t>(
                (pos + kTileElems <= numElems) ? kTileElems : (numElems - pos));
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            tileGet_(ub[s], inGm, srcBase + pos, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            for (uint32_t p = 0U; p < peerCount; ++p) {
                tilePut_(peerRingGm[p], dstBase[p] + pos, ub[s], n);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }

    // Fast single-peer path (compiles to zero loop overhead for 2-rank TP2)
    CATLASS_DEVICE
    void PushSinglePeer(
        AscendC::GlobalTensor<Element> const& inGm,
        uint64_t srcBase,
        AscendC::GlobalTensor<Element> const& peerRingGm,
        uint64_t dstBase,
        uint64_t numElems,
        AscendC::LocalTensor<Element> ub[2]) const
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        uint32_t step = 0U;
        for (uint64_t pos = 0ULL; pos < numElems; pos += kTileElems, ++step) {
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            const uint32_t n  = static_cast<uint32_t>(
                (pos + kTileElems <= numElems) ? kTileElems : (numElems - pos));
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            tileGet_(ub[s], inGm, srcBase + pos, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            tilePut_(peerRingGm, dstBase + pos, ub[s], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }

    // Multi-peer broadcast path (reads local HBM once per tile, fans out to all peers)
    template <uint32_t kMaxPeers>
    CATLASS_DEVICE
    void PushMultiPeers(
        AscendC::GlobalTensor<Element> const& inGm,
        uint64_t srcBase,
        AscendC::GlobalTensor<Element> const (&peerRingGm)[kMaxPeers],
        uint64_t const (&dstBase)[kMaxPeers],
        uint32_t peerCount,
        uint64_t numElems,
        AscendC::LocalTensor<Element> ub[2]) const
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        uint32_t step = 0U;
        for (uint64_t pos = 0ULL; pos < numElems; pos += kTileElems, ++step) {
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            const uint32_t n  = static_cast<uint32_t>(
                (pos + kTileElems <= numElems) ? kTileElems : (numElems - pos));
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            tileGet_(ub[s], inGm, srcBase + pos, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            for (uint32_t p = 0U; p < peerCount; ++p) {
                tilePut_(peerRingGm[p], dstBase[p] + pos, ub[s], n);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }

private:
    TileGet tileGet_;
    TilePut tilePut_;
};

// ============================================================================
// Layer 3 (Block): Double-Buffered 2D Dim1 Strided Scatter Block
//
// Scatters a contiguous slice [myOff, myOff + myElems) of shape [T, C] into
// output [T, worldSize * C] at column offset colOff with 64 KB ping-pong UB.
// ============================================================================
template <class ArchTag_, class ElementT_, uint32_t UB_STAGES_ = 2U, uint32_t kTileElems_ = 32768U>
class BlockDim1StridedScatter {
public:
    using ArchTag = ArchTag_;
    using Element = ElementT_;
    static constexpr uint32_t kUbStages  = UB_STAGES_;
    static constexpr uint32_t kTileElems = kTileElems_;
    static_assert(kUbStages == 2U, "Double-buffered scatter expects UB_STAGES == 2.");

    using TileGet = tile::TileRemoteCopyAligned<
        ArchTag, Element, Catccos::detail::CopyDirect::Get, Catccos::detail::CopyTransport::Mte>;
    using TilePut = tile::TileRemoteCopyAligned<
        ArchTag, Element, Catccos::detail::CopyDirect::Put, Catccos::detail::CopyTransport::Mte>;

    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<Element> const& srcGm,
        uint64_t srcBase,
        AscendC::GlobalTensor<Element> const& outGm,
        uint64_t myOff,
        uint64_t myElems,
        uint64_t C,
        uint64_t outRowStride,
        uint64_t colOff,
        AscendC::LocalTensor<Element> ub[2]) const
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(1);
        uint32_t step = 0U;
        uint64_t pos  = 0ULL;
        uint64_t r    = myOff / C;
        uint64_t c    = myOff - r * C;
        while (pos < myElems) {
            const uint64_t remRow = C - c;
            const uint64_t remTot = myElems - pos;
            uint64_t n64 = (remRow < remTot) ? remRow : remTot;
            if (n64 > kTileElems) {
                n64 = kTileElems;
            }
            const uint32_t n  = static_cast<uint32_t>(n64);
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            tileGet_(ub[s], srcGm, srcBase + pos, n);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            tilePut_(outGm, r * outRowStride + colOff + c, ub[s], n);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            pos += n64;
            c   += n64;
            if (c == C) {
                c = 0ULL;
                ++r;
            }
            ++step;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(1);
    }

private:
    TileGet tileGet_;
    TilePut tilePut_;
};

// ============================================================================
// Layer 3 (Block): Split-Phase Gamma-Add-RMSNorm Compute Block
//
// Splits local preparation (hidden 100% behind HCCS RTT) from peer reduction
// and IEEE-754 FP32 RMSNorm (overlapped with residual_out MTE3 writeback).
// ============================================================================
template <class ArchTag_, uint32_t kH_ = 2048U>
class BlockGammaAddRmsNorm {
public:
    using ArchTag = ArchTag_;
    static constexpr uint32_t kH = kH_;
    static constexpr float kInvH = 1.0f / static_cast<float>(kH);

    // Phase A (100% overlapped behind HCCS RTT): load residual & gamma,
    // cast local_x, residual, and gamma to FP32, and compute gamma + 1.0f.
    // Note: residual is kept separate in uResF and added ONLY AFTER all ranks
    // finish reducing x in a rank-symmetric FP32 order, guaranteeing bit-exact
    // cross-rank residual_out parity even under catastrophic cancellation.
    CATLASS_DEVICE
    void PrepareLocalOverlap(
        AscendC::GlobalTensor<bfloat16_t> const& resGm,
        AscendC::GlobalTensor<bfloat16_t> const& gamGm,
        uint64_t rowBase,
        uint32_t el,
        AscendC::LocalTensor<bfloat16_t>& uXLocBf,
        AscendC::LocalTensor<bfloat16_t>& uResBf,
        AscendC::LocalTensor<bfloat16_t>& uGamBf,
        AscendC::LocalTensor<float>& uXLocF,
        AscendC::LocalTensor<float>& uResF,
        AscendC::LocalTensor<float>& uGamF) const
    {
        AscendC::DataCopy(uResBf, resGm[rowBase], el);
        AscendC::DataCopy(uGamBf, gamGm[0], kH);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(uXLocF, uXLocBf, AscendC::RoundMode::CAST_NONE, el);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        AscendC::Cast(uResF, uResBf, AscendC::RoundMode::CAST_NONE, el);
        AscendC::Cast(uGamF, uGamBf, AscendC::RoundMode::CAST_NONE, kH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(uGamF, uGamF, 1.0f, kH);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Phase B1: Load first peer payload directly into uAccF (rank-0 start for myRank > 0).
    CATLASS_DEVICE
    void LoadPeerToAcc(
        AscendC::GlobalTensor<bfloat16_t> const& locDataGm,
        uint64_t dataOff,
        uint32_t el,
        AscendC::LocalTensor<bfloat16_t>& uPeerBf,
        AscendC::LocalTensor<float>& uAccF) const
    {
        AscendC::DataCopy(uPeerBf, locDataGm[dataOff], el);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);

        AscendC::Cast(uAccF, uPeerBf, AscendC::RoundMode::CAST_NONE, el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
    }

    // Phase B2: Load one peer's payload from local receive slot and accumulate in FP32.
    // Explicitly synchronizes V -> MTE2 on uPeerBf so multi-peer loops (TP4/TP8)
    // cannot overwrite uPeerBf before Cast completes reading it.
    CATLASS_DEVICE
    void AccumulatePeer(
        AscendC::GlobalTensor<bfloat16_t> const& locDataGm,
        uint64_t dataOff,
        uint32_t el,
        AscendC::LocalTensor<bfloat16_t>& uPeerBf,
        AscendC::LocalTensor<float>& uAccF,
        AscendC::LocalTensor<float>& uTmpF) const
    {
        AscendC::DataCopy(uPeerBf, locDataGm[dataOff], el);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);

        AscendC::Cast(uTmpF, uPeerBf, AscendC::RoundMode::CAST_NONE, el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(uAccF, uAccF, uTmpF, el);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
    }

    // Phase B3: Add local residual after cross-rank x reduction completes.
    CATLASS_DEVICE
    void AddTensorFp32(
        AscendC::LocalTensor<float>& uAccF,
        AscendC::LocalTensor<float> const& uRhsF,
        uint32_t el) const
    {
        AscendC::Add(uAccF, uAccF, uRhsF, el);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Phase C: Write residual_out asynchronously overlapped with exact FP32 RMSNorm,
    // then store normalized y_out.
    CATLASS_DEVICE
    void StoreResidualAndRmsNorm(
        AscendC::GlobalTensor<bfloat16_t> const& resOutGm,
        AscendC::GlobalTensor<bfloat16_t> const& yOutGm,
        uint64_t rowBase,
        uint32_t rCnt,
        uint32_t el,
        float eps,
        AscendC::LocalTensor<float>& uXLocF,
        AscendC::LocalTensor<float>& uTmpF,
        AscendC::LocalTensor<float>& uGamF,
        AscendC::LocalTensor<float>& uWorkF,
        AscendC::LocalTensor<bfloat16_t>& uOutBf) const
    {
        AscendC::Cast(uOutBf, uXLocF, AscendC::RoundMode::CAST_RINT, el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(resOutGm[rowBase], uOutBf, el);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);

        for (uint32_t r = 0U; r < rCnt; ++r) {
            const uint32_t off = r * kH;
            AscendC::Mul(uTmpF[off], uXLocF[off], uXLocF[off], kH);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(uWorkF, uTmpF[off], 64, 32, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(uWorkF[64], uWorkF, 32, 1, 1, 1, 1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(uWorkF[64], uWorkF[64], kInvH, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(uWorkF[64], uWorkF[64], eps, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(uWorkF[64], uWorkF[64], 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            const float invRms = 1.0f / uWorkF.GetValue(64);
            AscendC::Muls(uXLocF[off], uXLocF[off], invRms, kH);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(uXLocF[off], uXLocF[off], uGamF, kH);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::Cast(uOutBf, uXLocF, AscendC::RoundMode::CAST_RINT, el);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
        AscendC::DataCopy(yOutGm[rowBase], uOutBf, el);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

} // namespace xllm::catccos_comm::block

#endif // XLLM_CATCCOS_COMM_BLOCK_BLOCK_COMM_PIPELINE_HPP
