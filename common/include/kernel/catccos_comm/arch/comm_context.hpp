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

#ifndef XLLM_CATCCOS_COMM_ARCH_COMM_CONTEXT_HPP
#define XLLM_CATCCOS_COMM_ARCH_COMM_CONTEXT_HPP

#include <cstdint>

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catccos/arch/shmem_comm.hpp"

namespace xllm::catccos_comm::arch {

#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
using DefaultArchTag = Catlass::Arch::Ascend950;
#else
using DefaultArchTag = Catlass::Arch::AtlasA2;
#endif

constexpr uint32_t kMaxShmemRanks = 8U;
constexpr uint32_t kMaxShmemPeers = kMaxShmemRanks - 1U;

// ============================================================================
// Layer 1 (Arch): Direct-IPC 2-Rank Communication Adapter (TilingKey = 1)
//
// Implements the same Arch-layer concept as ShmemCommAdapter with zero GM
// state lookups, zero branches, and compile-time fixed 2-rank specialization
// for exact instruction-level parity with raw P2P IPC.
// ============================================================================
template <class ArchTag_ = DefaultArchTag>
class DirectIpcCommAdapter {
public:
    using ArchTag = ArchTag_;
    static constexpr bool kFixedTwoRank = true;
    static constexpr uint32_t kMaxPeers = 1U;

    struct Params {
        GM_ADDR localBase;
        GM_ADDR peerBase;
        uint32_t rankIdx;

        CATLASS_HOST_DEVICE
        Params() : localBase(nullptr), peerBase(nullptr), rankIdx(0U) {}

        CATLASS_HOST_DEVICE
        Params(GM_ADDR localBase_, GM_ADDR peerBase_, uint32_t rankIdx_ = 0U)
            : localBase(localBase_), peerBase(peerBase_), rankIdx(rankIdx_)
        {}
    };

    CATLASS_DEVICE
    DirectIpcCommAdapter() : localBase_(nullptr), peerBase_(nullptr), rankIdx_(0U) {}

    CATLASS_DEVICE
    explicit DirectIpcCommAdapter(Params const& params)
        : localBase_(params.localBase), peerBase_(params.peerBase), rankIdx_(params.rankIdx)
    {}

    CATLASS_DEVICE
    bool Init(Params const& params, uint64_t /*bytesPerPeer*/ = 0ULL)
    {
        if (params.localBase == nullptr || params.peerBase == nullptr || params.rankIdx >= 2U) {
            return false;
        }
        localBase_ = params.localBase;
        peerBase_  = params.peerBase;
        rankIdx_   = params.rankIdx;
        return true;
    }

    CATLASS_DEVICE
    uint32_t GetRankIdx() const { return rankIdx_; }

    CATLASS_DEVICE
    uint32_t GetRankSize() const { return 2U; }

    CATLASS_DEVICE
    uint32_t GetPeerCount() const { return 1U; }

    CATLASS_DEVICE
    uint32_t GetPeerRank(uint32_t /*peerSlot*/) const { return 1U - rankIdx_; }

    CATLASS_DEVICE
    uint32_t GetRecvSlotOnPeer(uint32_t /*peerSlot*/) const { return 0U; }

    CATLASS_DEVICE
    GM_ADDR GetLocalMem() const { return localBase_; }

    CATLASS_DEVICE
    GM_ADDR GetFastPeer0Mem() const { return peerBase_; }

    CATLASS_DEVICE
    uint32_t GetFastPeer0Rank() const { return 1U - rankIdx_; }

    CATLASS_DEVICE
    GM_ADDR GetPeerMemBySlot(uint32_t /*peerSlot*/) const { return peerBase_; }

private:
    GM_ADDR localBase_;
    GM_ADDR peerBase_;
    uint32_t rankIdx_;
};

// ============================================================================
// Layer 1 (Arch): Native CATCCOS + ACLSHMEM Multi-Rank Adapter (TilingKey = 2)
//
// Wraps official Catccos::Arch::ShmemComm (shmem_ptr / aclshmemx_barrier_all_vec)
// with two key micro-architectural optimizations for zero regression vs IPC:
//   1. Reads mype/npes directly from aclshmemi_get_state() (same single GM
//      cacheline as heap_base used by shmem_ptr, avoiding extra team_pools[0]
//      pointer chasing).
//   2. Resolves peer0 base into a dedicated scalar member (fastPeer0Base_) for
//      TP2 with zero stack-array spill, and is invoked overlapped behind the
//      kernel's initial MTE2 HBM load.
// Supports TP2 / TP4 / TP8 (rankSize in [2, kMaxShmemRanks]).
// ============================================================================
template <class ArchTag_ = DefaultArchTag>
class ShmemCommAdapter {
public:
    using ArchTag = ArchTag_;
    static constexpr bool kFixedTwoRank = false;
    static constexpr uint32_t kMaxPeers = kMaxShmemPeers;

    struct Params {
        GM_ADDR symmetricBase;

        CATLASS_HOST_DEVICE
        Params() : symmetricBase(nullptr) {}

        CATLASS_HOST_DEVICE
        explicit Params(GM_ADDR symmetricBase_) : symmetricBase(symmetricBase_) {}
    };

    CATLASS_DEVICE
    ShmemCommAdapter()
        : localBase_(nullptr), fastPeer0Base_(nullptr),
          fastPeer0Rank_(0U), rankIdx_(0U), rankSize_(0U), peerCount_(0U)
    {}

    CATLASS_DEVICE
    bool Init(Params const& params, uint64_t bytesPerPeer = 0ULL)
    {
        if (params.symmetricBase == nullptr) {
            return false;
        }
        // Validate ACLSHMEM device state and symmetric-heap bounds BEFORE calling shmem_ptr(),
        // because aclshmem_ptr() performs unchecked pointer arithmetic (p2p_heap[pe] + (ptr - heap_base)).
        __gm__ aclshmem_device_host_state_t* devState = aclshmemi_get_state();
        if (devState == nullptr || devState->heap_base == nullptr ||
            devState->p2p_device_heap_base == nullptr || devState->heap_size == 0U) {
            return false;
        }

        // Single-cacheline metadata fetch (avoids extra team_pools pointer chase)
        const int32_t myPe = aclshmemi_get_my_pe();
        const int32_t nPes = aclshmemi_get_total_pe();
        if (myPe < 0 || nPes < 2 || nPes > static_cast<int32_t>(kMaxShmemRanks) || myPe >= nPes) {
            return false;
        }

        const uint64_t symAddr  = reinterpret_cast<uint64_t>(params.symmetricBase);
        const uint64_t heapBase = reinterpret_cast<uint64_t>(devState->heap_base);
        const uint64_t heapSize = static_cast<uint64_t>(devState->heap_size);
        const uint32_t peerCnt  = static_cast<uint32_t>(nPes - 1);
        const uint64_t reqBytes = static_cast<uint64_t>(peerCnt) * bytesPerPeer;
        if (symAddr < heapBase || (symAddr - heapBase) >= heapSize ||
            reqBytes > (heapSize - (symAddr - heapBase))) {
            return false;
        }

        Catccos::Arch::ShmemComm::Params shmemParams(params.symmetricBase);
        shmemComm_.Init(shmemParams);

        localBase_ = params.symmetricBase;
        rankIdx_   = static_cast<uint32_t>(myPe);
        rankSize_  = static_cast<uint32_t>(nPes);
        peerCount_ = peerCnt;

        if (peerCount_ == 1U) {
            // TP2 register-only fast path: zero stack array access on hot path,
            // while also populating slot-0 entries so generic getters stay valid.
            fastPeer0Rank_ = 1U - rankIdx_;
            if (devState->p2p_device_heap_base[fastPeer0Rank_] == nullptr) {
                return false;
            }
            fastPeer0Base_ = reinterpret_cast<GM_ADDR>(
                shmemComm_.GetPeerMem(static_cast<int32_t>(fastPeer0Rank_)));
            if (fastPeer0Base_ == nullptr) {
                return false;
            }
            peerRanks_[0]      = fastPeer0Rank_;
            recvSlotOnPeer_[0] = 0U;
            peerBases_[0]      = fastPeer0Base_;
        } else {
            // TP4 / TP8 multi-rank resolution (resolved once per kernel)
            uint32_t slot = 0U;
            for (uint32_t r = 0U; r < rankSize_; ++r) {
                if (r == rankIdx_) {
                    continue;
                }
                if (devState->p2p_device_heap_base[r] == nullptr) {
                    return false;
                }
                GM_ADDR peerPtr =
                    reinterpret_cast<GM_ADDR>(shmemComm_.GetPeerMem(static_cast<int32_t>(r)));
                if (peerPtr == nullptr) {
                    return false;
                }
                peerRanks_[slot]      = r;
                recvSlotOnPeer_[slot] = (rankIdx_ < r) ? rankIdx_ : (rankIdx_ - 1U);
                peerBases_[slot]      = peerPtr;
                ++slot;
            }
            fastPeer0Rank_ = peerRanks_[0];
            fastPeer0Base_ = peerBases_[0];
        }
        return true;
    }

    CATLASS_DEVICE
    void CrossRankBarrier() { shmemComm_.CrossRankSync(); }

    CATLASS_DEVICE
    uint32_t GetRankIdx() const { return rankIdx_; }

    CATLASS_DEVICE
    uint32_t GetRankSize() const { return rankSize_; }

    CATLASS_DEVICE
    uint32_t GetPeerCount() const { return peerCount_; }

    CATLASS_DEVICE
    uint32_t GetPeerRank(uint32_t peerSlot) const { return peerRanks_[peerSlot]; }

    CATLASS_DEVICE
    uint32_t GetRecvSlotOnPeer(uint32_t peerSlot) const { return recvSlotOnPeer_[peerSlot]; }

    CATLASS_DEVICE
    GM_ADDR GetLocalMem() const { return localBase_; }

    CATLASS_DEVICE
    GM_ADDR GetFastPeer0Mem() const { return fastPeer0Base_; }

    CATLASS_DEVICE
    uint32_t GetFastPeer0Rank() const { return fastPeer0Rank_; }

    CATLASS_DEVICE
    GM_ADDR GetPeerMemBySlot(uint32_t peerSlot) const { return peerBases_[peerSlot]; }

private:
    Catccos::Arch::ShmemComm shmemComm_;
    GM_ADDR localBase_;
    GM_ADDR fastPeer0Base_;
    uint32_t fastPeer0Rank_;
    GM_ADDR peerBases_[kMaxPeers];
    uint32_t peerRanks_[kMaxPeers];
    uint32_t recvSlotOnPeer_[kMaxPeers];
    uint32_t rankIdx_;
    uint32_t rankSize_;
    uint32_t peerCount_;
};

} // namespace xllm::catccos_comm::arch

#endif // XLLM_CATCCOS_COMM_ARCH_COMM_CONTEXT_HPP
