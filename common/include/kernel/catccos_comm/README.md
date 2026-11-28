# CATCCOS + ACLSHMEM Communication Kernel Layer (`catccos_comm`)

Four-layer Ascend C communication template architecture shared by `xllm_p2p_allreduce_add_rms_norm` and `xllm_p2p_allgather_dim1`:

- **`arch/` (`comm_context.hpp`)**: Communication adapters (`DirectIpcCommAdapter` for Key 1 TP2 Direct-IPC; `ShmemCommAdapter` for Key 2 ACLSHMEM TP2–TP8) with null-mapping validation and TP2 register fast path.
- **`tile/` (`tile_remote_mte.hpp`)**: Directional MTE2/MTE3 remote copy, wrap-safe unsigned generation counter (`NextGen`, `WaitUntilGe -> bool`), and per-core error-slot recording (`local_gen[cid * 8 + 1]`).
- **`block/` (`block_comm_pipeline.hpp`)**: Vector-pipe overlap helpers (`PrepareLocalOverlap`), explicit `V_MTE2` peer-buffer handshakes, rank-symmetric FP32 reduction, and fused RMSNorm + BF16 cast.
- **`kernel/` (`p2p_allreduce_add_rms_norm_kernel.hpp`, `p2p_allgather_dim1_kernel.hpp`)**: Unified dual-mode kernels parameterized by `CommAdapter`.

## Runtime Contracts

1. **Single-Context Stream Serialization (A05)**: A given `(local_ipc, local_gen)` communication context MUST be executed sequentially on one NPU stream (or externally synchronized across streams via ACL events). Concurrent launches from multiple streams sharing the same `local_gen` and 2-slot ring buffer are undefined behavior.
2. **Mode Selection & Buffer Sizing**:
   - **Key 1 (Direct-IPC, TP2)**: Pass non-null `peer_ipc`. Required bytes:
     - `xllm_p2p_allreduce_add_rms_norm`: `local_ipc >= 4,227,072` bytes (`1 * (4 MiB + 32 KiB)`), `peer_ipc >= 4,227,072` bytes, `local_gen >= 512` `int64`s (or `>= 8 * (blockDim - 1) + 4`).
     - `xllm_p2p_allgather_dim1`: `local_ipc >= 33,562,624` bytes (`1 * (32 MiB + 8 KiB)`), `peer_ipc >= 33,562,624` bytes, `local_gen >= 1024` `int64`s.
   - **Key 2 (ACLSHMEM, TP2–TP8)**: Pass `peer_ipc = nullptr` and allocate `local_ipc` via `aclshmem_malloc`. Required bytes for `world_size = N` (`N_peers = N - 1`):
     - `xllm_p2p_allreduce_add_rms_norm`: `local_ipc >= (N - 1) * 4,227,072` bytes.
     - `xllm_p2p_allgather_dim1`: `local_ipc >= (N - 1) * 33,562,624` bytes; pass `rank = -N` so Host InferShape/Tiling and Device `aclshmemi_get_total_pe()` enforce matching `expectedWorldSize == N`.
3. **Device Error Reporting**: On initialization failure (`1`), world-size/capacity mismatch (`2`), or peer-wait timeout (`3`), the kernel writes a sticky positive status code to `local_gen[cid * 8 + 1]` and aborts without consuming stale ring slots or writing out-of-bounds memory. Subsequent launches preserve `local_gen[cid * 8 + 1]` until cleared by the caller.
4. **Bit-Exact Rank Symmetry**: `xllm_p2p_allreduce_add_rms_norm` accumulates all peers' `x` tensors in FP32 **before** adding `residual`. On TP2, IEEE-754 two-operand addition `x_0 + x_1 == x_1 + x_0` is bit-for-bit commutative for finite BF16 inputs; on TP4/TP8, ranks strictly accumulate in ascending rank order `(((x_0 + x_1) + ... + x_{N-1}) + residual)` so `residual_out` and `y_out` remain bit-identical across all TP ranks even under large-magnitude cancellation.
5. **ACLGraph Compatibility**: All ring slot indices and generation counters live in device memory (`local_gen`) with zero host-side per-step state mutation; graphs can be captured and replayed directly.
