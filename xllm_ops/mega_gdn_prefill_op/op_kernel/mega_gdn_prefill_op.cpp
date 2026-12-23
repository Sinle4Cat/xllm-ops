// A5 implementation is isolated; the non-A5 branch is upstream main fee3816.
#if defined(GDN_PREFILL_TARGET_A5) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#include "arch35/mega_gdn_prefill_op.cpp"
#else
// Qwen3.5 prefill Conv-to-gated-RMSNorm single-launch PTO kernel.

#include "gdn_prefill_arch.h"

struct MegaGdnPrefillOpKernelTilingData {
    uint32_t block_dim;
    uint32_t vector_task_count;
    uint32_t target_arch;
    uint32_t num_matrices;
    uint32_t batch_size;
    uint32_t num_heads;
    uint32_t num_key_heads;
    uint32_t token_block_size;
    uint32_t token_block_count;
    uint32_t base_dim;
    uint32_t base_dim_count;
    uint32_t conv_dim;
    uint32_t conv_state_slots;
    uint32_t conv_state_len;
    uint32_t ssm_state_slots;
    uint32_t checkpoint_stride;
    int64_t total_tokens;
    uint64_t ffts_addr;
    int64_t conv_slot_stride;
    int64_t ssm_slot_stride;
    uint32_t global_null;
};

#define GDN_PREFILL_COMPUTE_DTYPE half

#define GDN_COMPUTE_DTYPE GDN_PREFILL_COMPUTE_DTYPE
#define GDN_PUBLIC_DTYPE DTYPE_MIXED_QKV
#define MEGA_CHUNK_GDN_HELPERS_ONLY
#define MEGA_CHUNK_GDN_HELPER_NAMESPACE qwen35_e2e_pto
#define MEGA_GDN_BUILD_REV 2026082515

// A5 solve experiments.  The default remains the validated fp32 hybrid.
// Override this definition for candidate builds only:
//   0: Cube diagonals + fp32 AIV off-diagonal recurrence (baseline)
//   1: Cube diagonals with fp16 recurrent state + fp32 AIV off-diagonal
//   2: blocked Cube sums with fp16 Cube/AIV block handoffs
//   3: resident full-Cube solve with one final fp16 handoff
//   4: full-matrix Cube-resident Neumann solve with one final packed handoff
//   5: megagdn-pto recursive Cube solve with direct final GM store
//   6: megagdn-pto recursive Cube solve with packed AIV layout conversion
//   7: variant 6 with a true fp32 final Cube-to-AIV handoff
//   8: variant 7 identity-publication diagnostic
//   9: variant 8 with an AIV BSND-scatter bypass diagnostic
//  10: direct recursive Cube solve with a fused MIX completion handoff
//  11: direct BSND recursive Cube solve with fp32 final handoff
//  12: variant 11 with the solve buffer copied to the public output
//  13: variant 11 compatibility alias (Newton refinement removed)
//  14: variant 13 with the final BSND scatter striped across both AIVs
//  15: variant 14 with A5 vector/cache optimizations
//  16: variant 15 with head-major packed W/U/V_new internal data flow
//  17: variant 16 with A5 multi-batch group-QK reuse
//  18: variant 17 with directed A5 group-QK intra-block synchronization
//  19: variant 18 without redundant per-chunk H-to-O ready counters
//  20: variant 19 with one-round A5 group-QK double-mailbox lookahead
//  21: variant 16 with A5 per-chunk H/O producer-consumer overlap
//  22: variant 16 with a full-chunk 2x64 recursive solve
#ifndef MEGA_GDN_A5_SOLVE_VARIANT
#define MEGA_GDN_A5_SOLVE_VARIANT 16
#endif

#if defined(GDN_PREFILL_ARCH_A5)
#define MEGA_CHUNK_GDN_A5_DUAL_AIV_SOLVE
// Qwen GQA shares one K head across several value heads.  Build each K*K^T
// tile once per key head for packed multi-sequence prefill instead of
// repeating the identical Cube GEMM for every value head.
#define MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_KK
#if MEGA_GDN_A5_SOLVE_VARIANT != 4 && MEGA_GDN_A5_SOLVE_VARIANT != 5 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 6 && MEGA_GDN_A5_SOLVE_VARIANT != 7 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 8 && MEGA_GDN_A5_SOLVE_VARIANT != 9 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 10 && MEGA_GDN_A5_SOLVE_VARIANT != 11 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 12 && MEGA_GDN_A5_SOLVE_VARIANT != 13 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 14 && MEGA_GDN_A5_SOLVE_VARIANT != 15 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 16 && MEGA_GDN_A5_SOLVE_VARIANT != 17 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 18 && MEGA_GDN_A5_SOLVE_VARIANT != 19 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 20 && MEGA_GDN_A5_SOLVE_VARIANT != 21 && \
    MEGA_GDN_A5_SOLVE_VARIANT != 22
#define MEGA_CHUNK_GDN_A5_BLOCKED_CUBE_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT < 2
#define MEGA_CHUNK_GDN_A5_CUBE_DIAG_AIV_OFFDIAG
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 1
#define MEGA_CHUNK_GDN_A5_FP16_INTERMEDIATE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 0
#define MEGA_CHUNK_GDN_A5_CUBE_FP32_HANDOFF
#define MEGA_CHUNK_GDN_A5_SKIP_DIAGONAL_REFINEMENT
#define MEGA_CHUNK_GDN_A5_VECTOR_OFFDIAG
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 3
#define MEGA_CHUNK_GDN_A5_RESIDENT_FULL_CUBE_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 4
#define MEGA_CHUNK_GDN_A5_FULL_MATRIX_CUBE_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 5
#define MEGA_CHUNK_GDN_A5_REFERENCE_RECURSIVE_CUBE_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 10
#define MEGA_CHUNK_GDN_A5_REFERENCE_RECURSIVE_CUBE_SYNC_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 11 || MEGA_GDN_A5_SOLVE_VARIANT == 12 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 13 || MEGA_GDN_A5_SOLVE_VARIANT == 14 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 15 || MEGA_GDN_A5_SOLVE_VARIANT == 16 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 17 || MEGA_GDN_A5_SOLVE_VARIANT == 18 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 19 || MEGA_GDN_A5_SOLVE_VARIANT == 20 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 21 || MEGA_GDN_A5_SOLVE_VARIANT == 22
#define MEGA_CHUNK_GDN_A5_DIRECT_RECURSIVE_CUBE_FP32_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 14 || MEGA_GDN_A5_SOLVE_VARIANT == 15 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 16 || MEGA_GDN_A5_SOLVE_VARIANT == 17 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 18 || MEGA_GDN_A5_SOLVE_VARIANT == 19 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 20 || MEGA_GDN_A5_SOLVE_VARIANT == 21 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 22
#define MEGA_CHUNK_GDN_A5_DUAL_FP32_SCATTER
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 15 || MEGA_GDN_A5_SOLVE_VARIANT == 16 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 17 || MEGA_GDN_A5_SOLVE_VARIANT == 18 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 19 || MEGA_GDN_A5_SOLVE_VARIANT == 20 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 21 || MEGA_GDN_A5_SOLVE_VARIANT == 22
#define MEGA_CHUNK_GDN_A5_SINGLE_POST_SOLVE_SYNC
#define MEGA_CHUNK_GDN_A5_DUAL_AIV_WY
#define MEGA_CHUNK_GDN_A5_ENTIRE_CACHE_DCCI
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 16 || MEGA_GDN_A5_SOLVE_VARIANT == 17 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 18 || MEGA_GDN_A5_SOLVE_VARIANT == 19 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 20 || MEGA_GDN_A5_SOLVE_VARIANT == 21 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 22
#define MEGA_CHUNK_GDN_A5_PACKED_WUV
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 22
#define MEGA_CHUNK_GDN_A5_SPLIT64_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 17 || MEGA_GDN_A5_SOLVE_VARIANT == 18 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 19 || MEGA_GDN_A5_SOLVE_VARIANT == 20
#define MEGA_CHUNK_GDN_A5_GROUP_QK_REUSE
#define MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_QK
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 18 || MEGA_GDN_A5_SOLVE_VARIANT == 19 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 20
#define MEGA_CHUNK_GDN_A5_GROUP_QK_DIRECTED_SYNC
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 19 || MEGA_GDN_A5_SOLVE_VARIANT == 20
#define MEGA_CHUNK_GDN_A5_GROUP_QK_SKIP_HO_READY
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 20
#define MEGA_CHUNK_GDN_A5_GROUP_QK_DOUBLE_MAILBOX
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 21
#define MEGA_CHUNK_GDN_A5_HO_OVERLAP
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 12
#define MEGA_CHUNK_GDN_A5_DUMP_SOLVE_OUTPUT
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 6
#define MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_CUBE_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 7 || MEGA_GDN_A5_SOLVE_VARIANT == 8 || \
    MEGA_GDN_A5_SOLVE_VARIANT == 9
#define MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_CUBE_FP32_SOLVE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 8 || MEGA_GDN_A5_SOLVE_VARIANT == 9
#define MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_IDENTITY_PROBE
#endif
#if MEGA_GDN_A5_SOLVE_VARIANT == 9
#define MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_BSND_SCATTER_PROBE
#endif
#endif
#if defined(GDN_PREFILL_ARCH_A2A3)
#define MEGA_CHUNK_GDN_PRECOMPUTED_SOLVE_AUX
#define MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_KK
#define MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_QK
#define MEGA_CHUNK_GDN_A5_PACKED_WUV
#define MEGA_CHUNK_GDN_H_WS_6_TILES
#define MEGA_CHUNK_GDN_PACKED_A
#define MEGA_CHUNK_GDN_A2A3_FP32_WS
#define MEGA_CHUNK_GDN_A2A3_FP32_OWS
#endif
// Primary path on A2/A3 uses full-speed 10-bit FP16 (half) compute with FP32
// chunk_h state and FP32 Fixpipe mailboxes in chunk_h/chunk_o. An automatic
// BF16 safe-range fallback (qwen35_e2e_pto_bf16) handles extreme-range inputs.
#include "../../mega_chunk_gdn/op_kernel/mega_chunk_gdn.cpp"
#ifdef BSND_OFFSET
#undef BSND_OFFSET
#endif
#if defined(GDN_PREFILL_ARCH_A2A3)
#undef MEGA_CHUNK_GDN_HELPER_NAMESPACE
#undef GDN_COMPUTE_DTYPE
#define GDN_COMPUTE_DTYPE bfloat16_t
#define MEGA_CHUNK_GDN_HELPER_NAMESPACE qwen35_e2e_pto_bf16
#include "../../mega_chunk_gdn/op_kernel/mega_chunk_gdn.cpp"
#ifdef BSND_OFFSET
#undef BSND_OFFSET
#endif
#undef MEGA_CHUNK_GDN_A2A3_FP32_OWS
#undef MEGA_CHUNK_GDN_A2A3_FP32_WS
#undef MEGA_CHUNK_GDN_PACKED_A
#undef MEGA_CHUNK_GDN_H_WS_6_TILES
#undef MEGA_CHUNK_GDN_A5_PACKED_WUV
#undef MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_QK
#undef MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_KK
#undef MEGA_CHUNK_GDN_PRECOMPUTED_SOLVE_AUX
#endif
#undef MEGA_CHUNK_GDN_HELPER_NAMESPACE
#undef MEGA_CHUNK_GDN_HELPERS_ONLY
#if defined(GDN_PREFILL_ARCH_A5)
#undef MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_KK
#undef MEGA_CHUNK_GDN_A5_SPLIT64_SOLVE
#undef MEGA_CHUNK_GDN_A5_HO_OVERLAP
#undef MEGA_CHUNK_GDN_A5_GROUP_QK_DOUBLE_MAILBOX
#undef MEGA_CHUNK_GDN_A5_GROUP_QK_SKIP_HO_READY
#undef MEGA_CHUNK_GDN_A5_GROUP_QK_DIRECTED_SYNC
#undef MEGA_CHUNK_GDN_MULTI_BATCH_GROUP_QK
#undef MEGA_CHUNK_GDN_A5_GROUP_QK_REUSE
#undef MEGA_CHUNK_GDN_A5_PACKED_WUV
#undef MEGA_CHUNK_GDN_A5_ENTIRE_CACHE_DCCI
#undef MEGA_CHUNK_GDN_A5_DUAL_AIV_WY
#undef MEGA_CHUNK_GDN_A5_SINGLE_POST_SOLVE_SYNC
#undef MEGA_CHUNK_GDN_A5_DUAL_FP32_SCATTER
#undef MEGA_CHUNK_GDN_A5_DUMP_SOLVE_OUTPUT
#undef MEGA_CHUNK_GDN_A5_DIRECT_RECURSIVE_CUBE_FP32_SOLVE
#undef MEGA_CHUNK_GDN_A5_REFERENCE_RECURSIVE_CUBE_SYNC_SOLVE
#undef MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_BSND_SCATTER_PROBE
#undef MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_IDENTITY_PROBE
#undef MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_CUBE_FP32_SOLVE
#undef MEGA_CHUNK_GDN_A5_PACKED_RECURSIVE_CUBE_SOLVE
#undef MEGA_CHUNK_GDN_A5_REFERENCE_RECURSIVE_CUBE_SOLVE
#undef MEGA_CHUNK_GDN_A5_FULL_MATRIX_CUBE_SOLVE
#undef MEGA_CHUNK_GDN_A5_RESIDENT_FULL_CUBE_SOLVE
#undef MEGA_CHUNK_GDN_A5_SKIP_DIAGONAL_REFINEMENT
#undef MEGA_CHUNK_GDN_A5_VECTOR_OFFDIAG
#undef MEGA_CHUNK_GDN_A5_FP16_INTERMEDIATE
#undef MEGA_CHUNK_GDN_A5_CUBE_FP32_HANDOFF
#undef MEGA_CHUNK_GDN_A5_CUBE_DIAG_AIV_OFFDIAG
#undef MEGA_CHUNK_GDN_A5_BLOCKED_CUBE_SOLVE
#undef MEGA_CHUNK_GDN_A5_DUAL_AIV_SOLVE
#endif
#undef MEGA_GDN_A5_SOLVE_VARIANT
#undef GDN_PUBLIC_DTYPE
#undef GDN_COMPUTE_DTYPE

#define GDN_PREFILL_PACKED_QKV_DTYPE GDN_PREFILL_COMPUTE_DTYPE
#include "gdn_prefill_frontend.h"
#undef GDN_PREFILL_PACKED_QKV_DTYPE

namespace {
constexpr uint64_t kAlignBytes = 512;
constexpr uint64_t kDtypeBytes = 2;
constexpr uint64_t kFloatBytes = 4;
constexpr uint64_t kHeadDim = 128;
constexpr uint64_t kChunkSize = 128;
constexpr uint64_t kA2A3StreamWindowTokens = 8192;

AICORE inline uint64_t AlignWorkspace(uint64_t bytes)
{
    return (bytes + kAlignBytes - 1) / kAlignBytes * kAlignBytes;
}

#if defined(__CCE_AICORE__) && defined(GDN_PREFILL_ARCH_A2A3)
__aicore__ __attribute__((noinline)) void RunBf16FallbackFrontend(
    GM_ADDR win_mixed_qkv_ptr, GM_ADDR conv_weight_ptr,
    GM_ADDR win_conv_in_ptr, GM_ADDR conv_state_out_ptr,
    GM_ADDR win_conv_ri_ptr, GM_ADDR conv_state_write_indices_ptr,
    GM_ADDR win_cu_ptr, GM_ADDR packed_qkv_compute_ptr,
    GM_ADDR compact_conv_state_snapshot_ptr,
    const GdnPrefillFrontendTilingData &frontend_tiling,
    uint32_t batch_size, uint32_t conv_state_len,
    GM_ADDR win_a_ptr, GM_ADDR win_b_ptr, GM_ADDR a_log_ptr,
    GM_ADDR dt_bias_ptr, GM_ADDR g_ptr, GM_ADDR beta_compute_ptr,
    int64_t win_tokens, int32_t num_heads, int32_t vector_task_count,
    bool round_g_to_bf16, GM_ADDR minus_identity_ptr,
    GM_ADDR minus_identity_compute_ptr, bool &minus_id_is_bf16)
{
    gdn_prefill_frontend::RunConv<bfloat16_t>(
        win_mixed_qkv_ptr, conv_weight_ptr, win_conv_in_ptr, conv_state_out_ptr,
        win_conv_ri_ptr, conv_state_write_indices_ptr,
        win_cu_ptr, packed_qkv_compute_ptr,
        compact_conv_state_snapshot_ptr, frontend_tiling,
        batch_size, conv_state_len,
        nullptr, true);
    gdn_prefill_frontend::PrepareGate<bfloat16_t>(
        win_a_ptr, win_b_ptr, a_log_ptr, dt_bias_ptr, g_ptr, beta_compute_ptr,
        win_tokens, num_heads, vector_task_count, round_g_to_bf16);
    if (!minus_id_is_bf16) {
        qwen35_e2e_pto_bf16::mega_prepare_solve_constants<
            bfloat16_t, bfloat16_t>(
            reinterpret_cast<__gm__ bfloat16_t *>(minus_identity_ptr),
            reinterpret_cast<__gm__ bfloat16_t *>(minus_identity_compute_ptr),
            static_cast<int64_t>(kChunkSize * kChunkSize));
        minus_id_is_bf16 = true;
    }
#if defined(__DAV_C220_VEC__)
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
    qwen35_e2e_pto::SyncAllImpl<false>();
}

__aicore__ __attribute__((noinline)) void RestoreFp16SolveConstants(
    GM_ADDR minus_identity_ptr, GM_ADDR minus_identity_compute_ptr,
    bool &minus_id_is_bf16)
{
    qwen35_e2e_pto::mega_prepare_solve_constants<
        bfloat16_t, GDN_PREFILL_COMPUTE_DTYPE>(
        reinterpret_cast<__gm__ bfloat16_t *>(minus_identity_ptr),
        reinterpret_cast<__gm__ GDN_PREFILL_COMPUTE_DTYPE *>(
            minus_identity_compute_ptr),
        static_cast<int64_t>(kChunkSize * kChunkSize));
    minus_id_is_bf16 = false;
#if defined(__DAV_C220_VEC__)
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
    qwen35_e2e_pto::SyncAllImpl<false>();
}
#endif
}  // namespace

extern "C" __global__ __aicore__ void GDN_KERNEL_NAME(
    GM_ADDR mixed_qkv_ptr, GM_ADDR b_ptr, GM_ADDR a_ptr, GM_ADDR z_ptr,
    GM_ADDR conv_weight_ptr, GM_ADDR conv_state_ptr, GM_ADDR a_log_ptr,
    GM_ADDR dt_bias_ptr, GM_ADDR conv_state_read_indices_ptr,
    GM_ADDR conv_state_write_indices_ptr, GM_ADDR ssm_state_read_indices_ptr,
    GM_ADDR ssm_state_write_indices_ptr, GM_ADDR ssm_cache_ptr,
    GM_ADDR mask_lower_ptr, GM_ADDR mask_full_ptr, GM_ADDR minus_identity_ptr,
    GM_ADDR cu_seqlens_ptr, GM_ADDR norm_weight_ptr, GM_ADDR norm_output_ptr,
    GM_ADDR conv_state_out_ptr, GM_ADDR ssm_cache_out_ptr,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MegaGdnPrefillOpKernelTilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaGdnPrefillOpKernelTilingData,
                                tiling_data, tiling);

#ifdef __CCE_AICORE__
    if (tiling_data.target_arch != GDN_PREFILL_ARCH_ID) {
        return;
    }
    GM_ADDR user_workspace = AscendC::GetUserWorkspace(workspace);
    const uint32_t block_dim = tiling_data.block_dim;
    const uint32_t batch_size = tiling_data.batch_size;
    const uint32_t num_heads = tiling_data.num_heads;
    const uint32_t num_key_heads = tiling_data.num_key_heads;
    const int64_t total_tokens = tiling_data.total_tokens;
    const uint64_t tokens = static_cast<uint64_t>(total_tokens);
    const uint64_t heads = num_heads;
    const uint64_t key_heads = num_key_heads;
    const uint64_t matrices = tiling_data.num_matrices;
    const auto *cu_seqlens_gm =
        reinterpret_cast<const __gm__ int32_t *>(cu_seqlens_ptr);
    const bool use_stream_windows =
#if defined(GDN_PREFILL_ARCH_A5)
        false;
#else
        (batch_size == 1 && tokens > kA2A3StreamWindowTokens);
#endif
    const uint64_t eff_tokens =
        use_stream_windows ? kA2A3StreamWindowTokens : tokens;
    if (!qwen35_e2e_pto::IsValidVarlenCuSeqlensSchedule(
            cu_seqlens_gm, static_cast<int64_t>(batch_size), total_tokens,
            num_heads, tiling_data.num_matrices,
            static_cast<uint32_t>(kChunkSize), eff_tokens)) {
        return;
    }
    const uint64_t eff_matrices =
        use_stream_windows ? ((kA2A3StreamWindowTokens / kChunkSize) * heads)
                           : matrices;
    uint64_t offset = 0;

    GM_ADDR packed_qkv_compute_ptr = user_workspace + offset;
    offset += AlignWorkspace(
        eff_tokens * tiling_data.conv_dim * kDtypeBytes);
    GM_ADDR g_ptr = user_workspace + offset;
    offset += AlignWorkspace(eff_tokens * heads * kFloatBytes);
    GM_ADDR beta_compute_ptr = user_workspace + offset;
    offset += AlignWorkspace(eff_tokens * heads * kDtypeBytes);
    GM_ADDR minus_identity_compute_ptr = user_workspace + offset;
    offset += AlignWorkspace(3 * kChunkSize * kChunkSize * kDtypeBytes);
    GM_ADDR g_sum_ptr = user_workspace + offset;
    offset += AlignWorkspace(eff_tokens * heads * kFloatBytes);
    GM_ADDR g_t_ptr = g_ptr;
    GM_ADDR beta_t_ptr = user_workspace + offset;
    offset += AlignWorkspace(eff_tokens * heads * kDtypeBytes);

    const uint64_t conv_snap_bytes =
        static_cast<uint64_t>(batch_size) * tiling_data.conv_state_len *
        tiling_data.conv_dim * kDtypeBytes;
    const uint64_t token_mat_bytes = eff_tokens * heads * kChunkSize * kDtypeBytes;
#if defined(GDN_PREFILL_ARCH_A2A3)
    // 64 KiB per (chunk, head) slot: BF16 S_i in first 32 KiB, overwritten
    // in-place by FP32 precomputed Q@S (64 KiB) during chunk_h.
    const uint64_t s_mat_bytes = eff_matrices * kHeadDim * kHeadDim * kFloatBytes;
#else
    const uint64_t s_mat_bytes = eff_matrices * kHeadDim * kHeadDim * kDtypeBytes;
#endif
    GM_ADDR slot_a_matrix_ptr = user_workspace + offset;
    offset += AlignWorkspace(
        conv_snap_bytes > token_mat_bytes ? conv_snap_bytes : token_mat_bytes);
    GM_ADDR compact_conv_state_snapshot_ptr = slot_a_matrix_ptr;
    GM_ADDR a_matrix_ptr = slot_a_matrix_ptr;
    GM_ADDR w_ptr = slot_a_matrix_ptr;

    GM_ADDR slot_a_inv_ptr = user_workspace + offset;
    offset += AlignWorkspace(
        token_mat_bytes > s_mat_bytes ? token_mat_bytes : s_mat_bytes);
    GM_ADDR a_inv_ptr = slot_a_inv_ptr;
    GM_ADDR s_ptr = slot_a_inv_ptr;

    GM_ADDR u_ptr = user_workspace + offset;
    offset += AlignWorkspace(eff_tokens * heads * kHeadDim * kDtypeBytes);

    const uint64_t tile_bytes = kChunkSize * kChunkSize * kDtypeBytes;
#if defined(GDN_PREFILL_ARCH_A2A3)
    const uint64_t fp32_tile_bytes = kChunkSize * kChunkSize * kFloatBytes;
    // KKT (2 BF16 tiles = 1 FP32 ping QK tile), WY a1 (= 1 FP32 ping QKV tile),
    // WY a2 (= 1 BF16 ping QK_gated tile): 163,840 B/blk.
    GM_ADDR kkt_workspace_ptr = user_workspace + offset;
    GM_ADDR wy_workspace_a1_ptr =
        kkt_workspace_ptr + static_cast<uint64_t>(block_dim) * 2 * tile_bytes;
    GM_ADDR wy_workspace_a2_ptr =
        wy_workspace_a1_ptr + static_cast<uint64_t>(block_dim) * fp32_tile_bytes;
    offset += AlignWorkspace(
        static_cast<uint64_t>(block_dim) *
        (2 * tile_bytes + fp32_tile_bytes + tile_bytes));

    // H single-head (2 FP32 + 2 BF16 padded tiles = 198,656 B/blk), aliased
    // with O slot-0 (FP32 QK + FP32 QS/QKV + BF16 QK_gated = 163,840 B/blk).
    // Paired H aliases contiguous kkt_ws + h_ws (362,496 B/blk >= 330,752 B/blk).
    GM_ADDR h_workspace_ptr = user_workspace + offset;
    GM_ADDR o_workspace_qk_ptr = h_workspace_ptr;
    GM_ADDR o_workspace_qs_ptr =
        o_workspace_qk_ptr + static_cast<uint64_t>(block_dim) * fp32_tile_bytes;
    GM_ADDR o_workspace_gated_ptr =
        o_workspace_qs_ptr + static_cast<uint64_t>(block_dim) * fp32_tile_bytes;
    const uint64_t h_ws_per_block =
        2 * (fp32_tile_bytes + 512) + 2 * (tile_bytes + 512);
    offset += AlignWorkspace(
        static_cast<uint64_t>(block_dim) * h_ws_per_block);

    constexpr uint64_t kFp16SafeFlagStrideBytes = 64;
    GM_ADDR fp16_safe_flags_ptr = user_workspace + offset;
    GM_ADDR fp16_block_flags_ptr =
        fp16_safe_flags_ptr +
        static_cast<uint64_t>(block_dim) * 2ull * kFp16SafeFlagStrideBytes;
    offset += AlignWorkspace(
        static_cast<uint64_t>(block_dim) * 3ull * kFp16SafeFlagStrideBytes);
#else
    GM_ADDR kkt_workspace_ptr = user_workspace + offset;
    GM_ADDR wy_workspace_a1_ptr =
        kkt_workspace_ptr + static_cast<uint64_t>(block_dim) * 2 * tile_bytes;
    GM_ADDR wy_workspace_a2_ptr =
        wy_workspace_a1_ptr + static_cast<uint64_t>(block_dim) * tile_bytes;
    offset += AlignWorkspace(static_cast<uint64_t>(block_dim) * 4 * tile_bytes);

    GM_ADDR h_workspace_ptr = user_workspace + offset;
    GM_ADDR o_workspace_qk_ptr = h_workspace_ptr;
    GM_ADDR o_workspace_qs_ptr =
        o_workspace_qk_ptr + static_cast<uint64_t>(block_dim) * tile_bytes;
    GM_ADDR o_workspace_gated_ptr =
        o_workspace_qs_ptr + static_cast<uint64_t>(block_dim) * tile_bytes;
    offset += AlignWorkspace(
        static_cast<uint64_t>(block_dim) * 4 * (tile_bytes + 512));
#endif

    GM_ADDR win_ssm_fp32_ptr = nullptr;
    GM_ADDR win_cu_seqlens_ptr = nullptr;
    if (use_stream_windows) {
        win_ssm_fp32_ptr = user_workspace + offset;
        offset += AlignWorkspace(heads * kHeadDim * kHeadDim * kFloatBytes);
        win_cu_seqlens_ptr = user_workspace + offset;
    }

    qwen35_e2e_pto::mega_prepare_solve_constants<
        bfloat16_t, GDN_PREFILL_COMPUTE_DTYPE>(
        reinterpret_cast<__gm__ bfloat16_t *>(minus_identity_ptr),
        reinterpret_cast<__gm__ GDN_PREFILL_COMPUTE_DTYPE *>(
            minus_identity_compute_ptr),
        static_cast<int64_t>(kChunkSize * kChunkSize));
#if defined(GDN_PREFILL_ARCH_A2A3)
    bool minus_id_is_bf16 = false;
#endif

    const uint64_t loop_start =
        use_stream_windows ? static_cast<uint64_t>(cu_seqlens_gm[0]) : 0;
    const uint64_t loop_end =
        use_stream_windows ? static_cast<uint64_t>(cu_seqlens_gm[1]) : tokens;
    const uint64_t active_tokens = loop_end - loop_start;

#if defined(__DAV_C220_VEC__) && !defined(GDN_PREFILL_ARCH_A5)
    if (use_stream_windows && get_block_idx() == 0 && get_subblockid() == 0) {
        const uint64_t rem_tokens = active_tokens % kA2A3StreamWindowTokens;
        const int32_t last_win_tokens = static_cast<int32_t>(
            rem_tokens == 0 ? kA2A3StreamWindowTokens : rem_tokens);
        AscendC::GlobalTensor<int32_t> cu_gm;
        cu_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(win_cu_seqlens_ptr));
        cu_gm.SetValue(0, 0);
        cu_gm.SetValue(1, static_cast<int32_t>(kA2A3StreamWindowTokens));
        cu_gm.SetValue(16, 0);
        cu_gm.SetValue(17, last_win_tokens);
        __asm__ __volatile__("");
        AscendC::DataCacheCleanAndInvalid<
            int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_ALL>(cu_gm[0]);
        AscendC::DataCacheCleanAndInvalid<
            int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_ALL>(cu_gm[16]);
        __asm__ __volatile__("");
    }
#endif

    const bool round_g_to_bf16 =
#if defined(GDN_PREFILL_ARCH_A5)
        true;
#else
        false;
#endif
    const uint32_t token_core_budget =
        tiling_data.base_dim_count > 0 &&
                tiling_data.vector_task_count >= tiling_data.base_dim_count
            ? (tiling_data.vector_task_count / tiling_data.base_dim_count)
            : 1u;

    for (uint64_t tok_start = loop_start; tok_start < loop_end;
         tok_start += eff_tokens) {
        const uint64_t win_tokens =
            (loop_end - tok_start < eff_tokens) ? (loop_end - tok_start)
                                                : eff_tokens;
        const bool is_first_win = (tok_start == loop_start);
        const bool is_last_win = (tok_start + win_tokens >= loop_end);
        const uint64_t win_chunks = (win_tokens + kChunkSize - 1) / kChunkSize;
        const uint64_t win_matrices =
            use_stream_windows ? (win_chunks * heads) : matrices;

        GM_ADDR win_mixed_qkv_ptr =
            mixed_qkv_ptr + tok_start * tiling_data.conv_dim * kDtypeBytes;
        GM_ADDR win_b_ptr = b_ptr + tok_start * heads * kDtypeBytes;
        GM_ADDR win_a_ptr = a_ptr + tok_start * heads * kDtypeBytes;
        GM_ADDR win_z_ptr = z_ptr + tok_start * heads * kHeadDim * kDtypeBytes;
        GM_ADDR win_norm_output_ptr =
            norm_output_ptr + tok_start * heads * kHeadDim * kDtypeBytes;
        GM_ADDR win_cu_ptr =
            !use_stream_windows
                ? cu_seqlens_ptr
                : (is_last_win ? (win_cu_seqlens_ptr + 64) : win_cu_seqlens_ptr);

        GdnPrefillFrontendTilingData frontend_tiling{};
        frontend_tiling.num_heads = num_heads;
        frontend_tiling.num_key_heads = num_key_heads;
        if (use_stream_windows) {
            const uint32_t wt = static_cast<uint32_t>(win_tokens);
            const uint32_t tbs = (wt + token_core_budget - 1) / token_core_budget;
            frontend_tiling.token_block_size = tbs;
            frontend_tiling.token_block_count = (wt + tbs - 1) / tbs;
        } else {
            frontend_tiling.token_block_size = tiling_data.token_block_size;
            frontend_tiling.token_block_count = tiling_data.token_block_count;
        }
        frontend_tiling.base_dim = tiling_data.base_dim;
        frontend_tiling.base_dim_count = tiling_data.base_dim_count;
        frontend_tiling.conv_dim = tiling_data.conv_dim;
        frontend_tiling.conv_state_slots = tiling_data.conv_state_slots;
        frontend_tiling.total_tokens = static_cast<int64_t>(win_tokens);
        frontend_tiling.conv_slot_stride = tiling_data.conv_slot_stride;
        frontend_tiling.global_null = tiling_data.global_null;

        GM_ADDR win_conv_in_ptr = is_first_win ? conv_state_ptr : conv_state_out_ptr;
        GM_ADDR win_conv_ri_ptr =
            is_first_win ? conv_state_read_indices_ptr : conv_state_write_indices_ptr;

        gdn_prefill_frontend::RunConv<GDN_PREFILL_COMPUTE_DTYPE>(
            win_mixed_qkv_ptr, conv_weight_ptr, win_conv_in_ptr, conv_state_out_ptr,
            win_conv_ri_ptr, conv_state_write_indices_ptr,
            win_cu_ptr, packed_qkv_compute_ptr,
            compact_conv_state_snapshot_ptr, frontend_tiling,
            batch_size, tiling_data.conv_state_len
#if defined(GDN_PREFILL_ARCH_A2A3)
            , fp16_safe_flags_ptr, false
#endif
        );

#if defined(GDN_PREFILL_ARCH_A5)
        pipe_barrier(PIPE_ALL);
#endif

#ifdef E2E_STOP_AFTER_CONV
        pipe_barrier(PIPE_ALL);
        return;
#endif

        gdn_prefill_frontend::PrepareGate<GDN_PREFILL_COMPUTE_DTYPE>(
            win_a_ptr, win_b_ptr, a_log_ptr, dt_bias_ptr, g_ptr, beta_compute_ptr,
            static_cast<int64_t>(win_tokens), static_cast<int32_t>(num_heads),
            static_cast<int32_t>(tiling_data.vector_task_count),
            round_g_to_bf16);

        qwen35_e2e_pto::SyncAllImpl<false>();

#ifdef E2E_STOP_AFTER_FRONTEND
        return;
#endif

#ifdef E2E_STOP_AFTER_CAST
        return;
#endif

#if defined(GDN_PREFILL_ARCH_A2A3)
        bool use_bf16_fallback = false;
#if defined(__DAV_C220_VEC__)
        {
            // Single MTE2 burst (L2 broadcast, 0 DCCI!) loads all 2*block_dim AIV flags
            // into UB, then AIV0 publishes 1 disjoint block-private cacheline to its AIC.
            const uint32_t flag_count = block_dim * 2u;
            __ubuf__ float *flags_ub_f =
                reinterpret_cast<__ubuf__ float *>(static_cast<uintptr_t>(0));
            copy_gm_to_ubuf(
                flags_ub_f,
                reinterpret_cast<__gm__ float *>(fp16_safe_flags_ptr),
                0, 1, static_cast<uint16_t>(flag_count * 2u), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            __ubuf__ int32_t *flags_ub =
                reinterpret_cast<__ubuf__ int32_t *>(static_cast<uintptr_t>(0));
            for (uint32_t fi = 0; fi < flag_count; ++fi) {
                if (flags_ub[static_cast<int32_t>(fi) * 16] != 0) {
                    use_bf16_fallback = true;
                    break;
                }
            }
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
            if (get_subblockid() == 0) {
                const int64_t block_flag_off =
                    static_cast<int64_t>(get_block_idx()) * 16;
                AscendC::GlobalTensor<int32_t> block_flags_gm;
                block_flags_gm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t *>(fp16_block_flags_ptr));
                block_flags_gm.SetValue(
                    block_flag_off, use_bf16_fallback ? 1 : 0);
                __asm__ __volatile__("");
                AscendC::DataCacheCleanAndInvalid<
                    int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                    AscendC::DcciDst::CACHELINE_ALL>(
                    block_flags_gm[block_flag_off]);
                __asm__ __volatile__("");
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
            ffts_cross_core_sync(
                PIPE_MTE3,
                qwen35_e2e_pto::GetffstMsg(0x02, pto::SYNC_AIV_FLAG));
        }
#elif defined(__DAV_C220_CUBE__)
        {
            wait_flag_dev(pto::SYNC_AIV_FLAG);
            auto *block_flags_raw =
                reinterpret_cast<__gm__ int32_t *>(fp16_block_flags_ptr);
            const int64_t block_flag_off =
                static_cast<int64_t>(get_block_idx()) * 16;
            __gm__ int64_t *flag_line = reinterpret_cast<__gm__ int64_t *>(
                block_flags_raw + block_flag_off);
            dcci(flag_line, cache_line_t::SINGLE_CACHE_LINE,
                 dcci_dst_t::CACHELINE_OUT);
            __gm__ volatile int32_t *flag_ptr =
                block_flags_raw + block_flag_off;
            use_bf16_fallback = (*flag_ptr != 0);
        }
#endif
        if (use_bf16_fallback) {
            RunBf16FallbackFrontend(
                win_mixed_qkv_ptr, conv_weight_ptr, win_conv_in_ptr,
                conv_state_out_ptr, win_conv_ri_ptr,
                conv_state_write_indices_ptr, win_cu_ptr,
                packed_qkv_compute_ptr, compact_conv_state_snapshot_ptr,
                frontend_tiling, batch_size, tiling_data.conv_state_len,
                win_a_ptr, win_b_ptr, a_log_ptr, dt_bias_ptr, g_ptr,
                beta_compute_ptr, static_cast<int64_t>(win_tokens),
                static_cast<int32_t>(num_heads),
                static_cast<int32_t>(tiling_data.vector_task_count),
                round_g_to_bf16, minus_identity_ptr,
                minus_identity_compute_ptr, minus_id_is_bf16);
        } else if (minus_id_is_bf16) {
            RestoreFp16SolveConstants(
                minus_identity_ptr, minus_identity_compute_ptr,
                minus_id_is_bf16);
        }
#endif

        const uint64_t q_bytes = win_tokens * key_heads * kHeadDim * kDtypeBytes;
        GM_ADDR q_ptr = packed_qkv_compute_ptr;
        GM_ADDR k_ptr = q_ptr + q_bytes;
        GM_ADDR v_ptr = k_ptr + q_bytes;
        GM_ADDR v_new_ptr = v_ptr;

        __gm__ float *carry_in_fp32 =
            (use_stream_windows && !is_first_win)
                ? reinterpret_cast<__gm__ float *>(win_ssm_fp32_ptr)
                : nullptr;
        __gm__ float *carry_out_fp32 =
            (use_stream_windows && !is_last_win)
                ? reinterpret_cast<__gm__ float *>(win_ssm_fp32_ptr)
                : nullptr;

        // On A2/A3 with EnableHoOverlap=false, kkt_workspace_ptr and
        // h_workspace_ptr are contiguous and dead during chunk_h, providing
        // block_dim * (163,840 + 198,656) = block_dim * 362,496 B
        // (>= 330,752 B/blk = 4 FP32 + 2 BF16 padded tiles) for paired chunk_h.
#if defined(GDN_PREFILL_ARCH_A2A3)
        GM_ADDR h_stage_ws_ptr =
            (static_cast<uint64_t>(batch_size) * heads >
             static_cast<uint64_t>(block_dim))
                ? kkt_workspace_ptr
                : h_workspace_ptr;
#else
        GM_ADDR h_stage_ws_ptr = h_workspace_ptr;
#endif
        if (TILING_KEY_IS(101)) {
#if defined(GDN_PREFILL_ARCH_A2A3)
            if (use_bf16_fallback) {
                qwen35_e2e_pto_bf16::mega_kernel_impl<true, true, true, false, true, true, half, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            } else
#endif
            {
                qwen35_e2e_pto::mega_kernel_impl<true, true, true, false, true, true, half, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            }
        } else if (TILING_KEY_IS(102)) {
#if defined(GDN_PREFILL_ARCH_A2A3)
            if (use_bf16_fallback) {
                qwen35_e2e_pto_bf16::mega_kernel_impl<true, true, true, false, true, true, bfloat16_t, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            } else
#endif
            {
                qwen35_e2e_pto::mega_kernel_impl<true, true, true, false, true, true, bfloat16_t, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            }
        } else if (TILING_KEY_IS(100)) {
#if defined(GDN_PREFILL_ARCH_A2A3)
            if (use_bf16_fallback) {
                qwen35_e2e_pto_bf16::mega_kernel_impl<true, true, true, false, true, true, float, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            } else
#endif
            {
                qwen35_e2e_pto::mega_kernel_impl<true, true, true, false, true, true, float, true>(
                    q_ptr, k_ptr, v_ptr, g_ptr, beta_compute_ptr, mask_lower_ptr,
                    mask_full_ptr, minus_identity_compute_ptr, win_cu_ptr,
                    win_norm_output_ptr, g_sum_ptr,
                    g_t_ptr, beta_t_ptr, a_matrix_ptr, a_matrix_ptr, a_inv_ptr, w_ptr,
                    u_ptr, s_ptr, v_new_ptr, s_ptr, s_ptr,
                    1, kkt_workspace_ptr,
                    wy_workspace_a1_ptr, wy_workspace_a2_ptr, h_stage_ws_ptr,
                    o_workspace_qk_ptr, o_workspace_qs_ptr, o_workspace_gated_ptr,
                    static_cast<int32_t>(heads), num_key_heads, batch_size,
                    static_cast<int64_t>(win_tokens), static_cast<int64_t>(win_tokens),
                    static_cast<uint32_t>(win_matrices), tiling_data.ffts_addr,
                    win_z_ptr, norm_weight_ptr, ssm_cache_out_ptr,
                    ssm_state_write_indices_ptr, 1, ssm_cache_ptr,
                    ssm_state_read_indices_ptr,
                    static_cast<int64_t>(tiling_data.ssm_state_slots),
                    carry_in_fp32, carry_out_fp32,
                    tiling_data.ssm_slot_stride, tiling_data.global_null);
            }
        }

        if (!is_last_win) {
#if defined(GDN_PREFILL_ARCH_A2A3) && defined(__DAV_C220_VEC__)
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
            qwen35_e2e_pto::SyncAllImpl<false>();
        }
    }
#if defined(GDN_PREFILL_ARCH_A2A3) && defined(__DAV_C220_VEC__)
    // A PIPE_ALL barrier orders issued work but does not acknowledge the final
    // GM stores. Drain MTE3 once before kernel completion so output and state
    // cache writes are visible to the following op and to host-side checks.
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
    pipe_barrier(PIPE_ALL);
#endif
}

#undef GDN_PREFILL_COMPUTE_DTYPE

#endif
