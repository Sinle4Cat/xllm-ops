/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include "kernel_operator.h"
#include <pto/pto-inst.hpp>

namespace gdn_sync {
constexpr uint16_t kEventIdOffset = 8;
constexpr uint16_t kEventIdMask = 0xf;
constexpr uint16_t kVecCoreIdOffset = 16;

AICORE inline void InitAddress(uint64_t fftsAddr)
{
#if defined(PTO_NPU_ARCH_A2A3)
    set_ffts_base_addr(fftsAddr);
#else
    (void)fftsAddr;
#endif
}

AICORE inline void VectorBarrier()
{
#if defined(PTO_NPU_ARCH_A2A3)
    pipe_barrier(PIPE_V);
#else
    pipe_barrier(PIPE_ALL);
#endif
}

template <pipe_t Pipe>
AICORE inline void Signal(uint16_t config)
{
#if defined(PTO_NPU_ARCH_A5)
    const uint16_t eventId = (config >> kEventIdOffset) & kEventIdMask;
    pipe_barrier(PIPE_ALL);
#if defined(__DAV_CUBE__)
    set_intra_block(Pipe, eventId);
    set_intra_block(Pipe, eventId + kVecCoreIdOffset);
#elif defined(__DAV_VEC__)
    set_intra_block(Pipe, eventId);
#endif
#else
    ffts_cross_core_sync(Pipe, config);
#endif
}

template <pipe_t Pipe>
AICORE inline void Wait(uint16_t eventId)
{
#if defined(PTO_NPU_ARCH_A5)
    wait_intra_block(Pipe, eventId);
#if defined(__DAV_CUBE__)
    wait_intra_block(Pipe, eventId + kVecCoreIdOffset);
#endif
    pipe_barrier(PIPE_ALL);
#else
    wait_flag_dev(eventId);
#endif
}

AICORE inline void RecordVecGm(uint16_t config)
{
#if defined(PTO_NPU_ARCH_A5)
    const uint16_t eventId = (config >> kEventIdOffset) & kEventIdMask;
    set_intra_block(PIPE_MTE3, eventId);
#else
    ffts_cross_core_sync(PIPE_MTE3, config);
#endif
}

AICORE inline void WaitVecGm(uint16_t eventId)
{
#if defined(PTO_NPU_ARCH_A5)
    wait_intra_block(PIPE_MTE2, eventId);
#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_MTE2, eventId + kVecCoreIdOffset);
#endif
#else
    wait_flag_dev(eventId);
#endif
}

AICORE inline void AllocateVecGm(uint16_t eventId)
{
#if defined(PTO_NPU_ARCH_A5)
    wait_intra_block(PIPE_MTE3, eventId);
#else
    wait_flag_dev(eventId);
#endif
}

AICORE inline void FreeVecGm(uint16_t config)
{
#if defined(PTO_NPU_ARCH_A5)
    const uint16_t eventId = (config >> kEventIdOffset) & kEventIdMask;
    set_intra_block(PIPE_MTE1, eventId);
    set_intra_block(PIPE_MTE1, eventId + kVecCoreIdOffset);
#else
    ffts_cross_core_sync(PIPE_FIX, config);
#endif
}

#if defined(PTO_NPU_ARCH_A2A3)
// Computes dst[r, c] = row_blocks[r, 0] - col_row[c] for all r in [0, Rows),
// c in [0, Cols), where row_blocks is a [Rows, 8] FP32 tile produced by
// TROWEXPAND (VBRCB) from a [Rows, 1] column vector. Avoids both scalar V->S
// TROWEXPAND flushes and full-matrix TCOLEXPAND materialization on DAV_C220.
template <int32_t Rows, int32_t Cols, typename TileDst, typename TileRowBlocks,
          typename TileCol>
__tf__ PTO_INTERNAL void RowSubColFp32(TileDst &dst,
                                       TileRowBlocks &row_blocks,
                                       TileCol &col_row)
{
#if defined(__DAV_C220_VEC__)
    static_assert(Rows > 0 && Rows <= 255 && (Cols % 64) == 0,
                  "RowSubColFp32 requires 1..255 rows and 64-aligned cols.");
    __ubuf__ float *dst_ptr = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(dst.data()));
    __ubuf__ float *row_ptr = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(row_blocks.data()));
    __ubuf__ float *col_ptr = reinterpret_cast<__ubuf__ float *>(
        __cce_get_tile_ptr(col_row.data()));
    constexpr uint8_t kDstRepStride = static_cast<uint8_t>(Cols / 8);
    set_mask_norm();
    set_vector_mask(-1, -1);
    for (int32_t c = 0; c < Cols; c += 64) {
        vsub(dst_ptr + c, row_ptr, col_ptr + c, static_cast<uint8_t>(Rows),
             1, 0, 1, kDstRepStride, 1, 0);
    }
#else
    (void)dst;
    (void)row_blocks;
    (void)col_row;
#endif
}

// Returns true when W/U/V_new can use the [num_chunks, H, C, D] chunk-packed
// layout (32 KiB head stride, avoiding 256 KiB / 2 MiB power-of-2 L2 bank
// conflicts on A2/A3 while keeping every chunk contiguous with stride D).
// Supports both single-sequence and aligned multi-batch inputs; unaligned
// varlen falls back to [H, total_tokens, D] head-major contiguous storage.
template <int32_t ChunkSize>
AICORE inline bool CanUseChunkPackedWuv(
    __gm__ int32_t *cu_seqlens, int64_t batch_size, int64_t total_tokens)
{
    if (total_tokens <= 0 || (total_tokens % ChunkSize) != 0) {
        return false;
    }
    if (cu_seqlens == nullptr) {
        return true;
    }
    if (batch_size <= 0) {
        return false;
    }
    if (cu_seqlens[0] != 0 ||
        static_cast<int64_t>(cu_seqlens[batch_size]) != total_tokens) {
        return false;
    }
    for (int64_t si = 0; si < batch_size; ++si) {
        const int64_t len = static_cast<int64_t>(cu_seqlens[si + 1]) -
                            static_cast<int64_t>(cu_seqlens[si]);
        if (len < 0 || (len % ChunkSize) != 0) {
            return false;
        }
    }
    return true;
}
#endif
}  // namespace gdn_sync
