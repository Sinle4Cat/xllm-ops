# Qwen3.5-35B-A3B C16 fusions

These Ascend C kernels implement three BF16 stages of Qwen3.5-35B-A3B
decode with 16 tokens and hidden size 2048.

| Kernel | Stage | AIV blocks |
| --- | --- | ---: |
| `qwen_c16_route` | TopK softmax and local expert routing | 16 |
| `qwen_c16_moe_tail` | Shared expert weighting, add, and GammaAddRmsNorm | 16 |
| `qwen_c16_fia_gate` | FIA output gating with Sigmoid and Mul | 32 |

## Build and call

With the CANN 9.1.0 toolkit environment sourced, build from the repository root.

```bash
cmake -S xllm_ops/qwen_c16_fusions -B build/qwen_c16_fusions
cmake --build build/qwen_c16_fusions --parallel
```

The default SoC is `Ascend910_9382`. Load
`build/qwen_c16_fusions/lib/libqwen_c16_fusions.so` and use the
`aclrtlaunch_qwen_c16_*` entry points with the block counts above and the
caller's ACL stream. All buffers are contiguous device tensors. Tensor
arguments are listed below in launch order after the block count and stream.

### Routing

Inputs `logits` and `hidden` are BF16 with shapes `[16, 256]` and
`[16, 2048]`. The kernel selects and normalizes the top eight scores per
token and groups the routes for 128 local experts. The final scalar
`expertStart` is INT32 and takes value 0 or 128.

| Argument after inputs | Type | Shape | Contents |
| --- | --- | --- | --- |
| `scales` | BF16 | `[16, 8]` | Normalized TopK weights |
| `ids` | INT32 | `[16, 8]` | Global TopK expert IDs |
| `expanded` | BF16 | `[128, 2048]` | Local token rows in expert order. The first `sum(counts)` rows are valid. |
| `rowMap` | INT32 | `[128]` | Expanded row for each flattened TopK slot, or -1 for a remote expert |
| `counts` | INT64 | `[128]` | Token counts in local expert order |
| `syncWorkspace` | INT32 | `[16, 8]` | Caller-owned synchronization workspace |

Zero `syncWorkspace` on the launch stream before the first routing call of
each forward. For ACL Graph, capture that clear so it runs on each replay.
Reuse the workspace across ordered calls on the same stream and allocate a
separate workspace for concurrent calls.

### MoE tail

The BF16 inputs are `routed` and `shared` with shape `[16, 2048]`,
`gate` with shape `[16, 1]`, `residual` with shape `[16, 2048]`,
and `gamma` with shape `[2048]`, in that order. The kernel weights the
shared output by `gate`, adds the routed output, and applies residual
addition and RMS normalization. It preserves the BF16 rounding of the split
path. The outputs are `y` and `residualOut` in BF16 `[16, 2048]` and
`rstd` in FP32 `[16, 1]`. Pass them in the order `y, rstd, residualOut`.
The final arguments are FP32 `epsilon` and UINT32 `addGammaOffset`. Pass
1 to apply `1 + gamma` or 0 to apply `gamma`.

### FIA gate

Pass `activation, gate, y` as BF16 `[16, 2048]` tensors. The kernel
computes `y = activation * sigmoid(gate)` with BF16 rounding after the
sigmoid.
