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

#ifndef XLLM_CATCCOS_COMM_TILE_TILE_REMOTE_MTE_HPP
#define XLLM_CATCCOS_COMM_TILE_TILE_REMOTE_MTE_HPP

#include <cstdint>

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catccos/detail/remote_copy_type.hpp"

namespace xllm::catccos_comm::tile {

// ============================================================================
// Layer 2 (Tile): Aligned MTE Remote Copy Primitives
//
// Parameterized by official Catccos::detail::{CopyDirect, CopyTransport}.
// Specializes 32B-aligned contiguous UB <-> remote GM transfers onto direct
// AscendC::DataCopy rather than DataCopyPad to guarantee peak HCCS throughput
// and zero instruction bloat vs hand-tuned Davinci kernels.
// ============================================================================
template <
    class ArchTag,
    class ElementT,
    Catccos::detail::CopyDirect CopyDirect_,
    Catccos::detail::CopyTransport CopyTransport_>
struct TileRemoteCopyAligned {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported TileRemoteCopyAligned specialization.");
};

template <class ArchTag, class ElementT>
struct TileRemoteCopyAligned<
    ArchTag,
    ElementT,
    Catccos::detail::CopyDirect::Put,
    Catccos::detail::CopyTransport::Mte> {
    using Element = ElementT;
    static constexpr Catccos::detail::CopyDirect kDirection = Catccos::detail::CopyDirect::Put;
    static constexpr Catccos::detail::CopyTransport kTransport = Catccos::detail::CopyTransport::Mte;

    CATLASS_DEVICE
    void operator()(
        AscendC::GlobalTensor<Element> const& dstRemoteGm,
        uint64_t dstOffsetElems,
        AscendC::LocalTensor<Element> const& srcUb,
        uint32_t countElems) const
    {
        AscendC::DataCopy(dstRemoteGm[dstOffsetElems], srcUb, countElems);
    }
};

template <class ArchTag, class ElementT>
struct TileRemoteCopyAligned<
    ArchTag,
    ElementT,
    Catccos::detail::CopyDirect::Get,
    Catccos::detail::CopyTransport::Mte> {
    using Element = ElementT;
    static constexpr Catccos::detail::CopyDirect kDirection = Catccos::detail::CopyDirect::Get;
    static constexpr Catccos::detail::CopyTransport kTransport = Catccos::detail::CopyTransport::Mte;

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const& dstUb,
        AscendC::GlobalTensor<Element> const& srcRemoteGm,
        uint64_t srcOffsetElems,
        uint32_t countElems) const
    {
        AscendC::DataCopy(dstUb, srcRemoteGm[srcOffsetElems], countElems);
    }
};

// ============================================================================
// Layer 2 (Tile): Low-Latency Cross-Rank Signal / Wait Primitive
//
// Avoids the PipeBarrier<PIPE_ALL>() inside Catccos::Arch::CheckRankOverFlag's
// spin loop, using targeted MTE2_S synchronization for minimal HCCS poll
// latency while maintaining 64-byte cacheline-isolated per-core signal slots.
// ============================================================================
template <class ArchTag>
struct TileCrossRankSignal {
    static constexpr uint32_t kFlagUnitI64   = 4U; // 32 B aligned transfer unit
    static constexpr uint32_t kFlagStrideI64 = 8U; // 64 B cacheline stride

    CATLASS_DEVICE
    void Publish(
        AscendC::GlobalTensor<int64_t> const& remoteFlagsGm,
        uint64_t flagOffsetI64,
        AscendC::LocalTensor<int64_t> const& ubFlag) const
    {
        AscendC::DataCopy(remoteFlagsGm[flagOffsetI64], ubFlag, kFlagUnitI64);
    }

    CATLASS_DEVICE
    static int64_t NextGen(int64_t prevGen)
    {
        return static_cast<int64_t>(static_cast<uint64_t>(prevGen) + 1ULL);
    }

    CATLASS_DEVICE
    bool WaitUntilGe(
        AscendC::GlobalTensor<int64_t> const& localFlagsGm,
        uint64_t flagOffsetI64,
        AscendC::LocalTensor<int64_t>& ubPoll,
        int64_t targetGen,
        int32_t maxSpins) const
    {
        const uint64_t targetU = static_cast<uint64_t>(targetGen);
        for (int32_t spin = 0; spin < maxSpins; ++spin) {
            AscendC::DataCopy(ubPoll, localFlagsGm[flagOffsetI64], kFlagUnitI64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
            const uint64_t obsU = static_cast<uint64_t>(ubPoll.GetValue(0));
            if (static_cast<int64_t>(obsU - targetU) >= 0LL) {
                return true;
            }
        }
        return false;
    }

    CATLASS_DEVICE
    void RecordError(
        AscendC::GlobalTensor<int64_t> const& localGenGm,
        uint64_t genOffsetI64,
        AscendC::LocalTensor<int64_t>& ubFlag,
        int64_t errCode) const
    {
        // Strictly sticky (first-error-wins): preserve any existing non-zero error code until caller clears it.
        if (ubFlag.GetValue(1) == 0LL) {
            ubFlag.SetValue(1, errCode);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(1);
        AscendC::DataCopy(localGenGm[genOffsetI64], ubFlag, kFlagUnitI64);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

} // namespace xllm::catccos_comm::tile

#endif // XLLM_CATCCOS_COMM_TILE_TILE_REMOTE_MTE_HPP
