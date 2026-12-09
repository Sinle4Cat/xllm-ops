import pytest
import torch
import torch.nn.functional as F

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


CHUNK_SIZE = 128


def _has_npu():
    return hasattr(torch, "npu") and torch.npu.is_available()


pytestmark = pytest.mark.skipif(not _has_npu(), reason="NPU is required")


QWEN35_TP_HEAD_CONFIGS = [
    pytest.param(16, 16, id="V16-TP1"),
    pytest.param(8, 8, id="V16-TP2"),
    pytest.param(4, 4, id="V16-TP4"),
    pytest.param(2, 2, id="V16-TP8"),
    pytest.param(1, 1, id="V16-TP16"),
    pytest.param(32, 16, id="V32-TP1"),
    pytest.param(16, 8, id="V32-TP2"),
    pytest.param(8, 4, id="V32-TP4"),
    pytest.param(4, 2, id="V32-TP8"),
    pytest.param(2, 1, id="V32-TP16"),
    pytest.param(48, 16, id="V48-TP1"),
    pytest.param(24, 8, id="V48-TP2"),
    pytest.param(12, 4, id="V48-TP4"),
    pytest.param(6, 2, id="V48-TP8"),
    pytest.param(3, 1, id="V48-TP16"),
    pytest.param(64, 16, id="V64-TP1"),
    pytest.param(32, 8, id="V64-TP2"),
    pytest.param(16, 4, id="V64-TP4"),
    pytest.param(8, 2, id="V64-TP8"),
    pytest.param(4, 1, id="V64-TP16"),
]


SUPPORTED_HEAD_CONFIGS = QWEN35_TP_HEAD_CONFIGS + [
    pytest.param(32, 4, id="H32-Hg4"),
    pytest.param(32, 32, id="H32-Hg32"),
    pytest.param(48, 8, id="H48-Hg8"),
    pytest.param(48, 12, id="H48-Hg12"),
    pytest.param(64, 4, id="H64-Hg4"),
    pytest.param(64, 8, id="H64-Hg8"),
]


def _assert_close(name, actual, expected):
    diff = (actual.float().cpu() - expected.float()).abs()
    max_abs = diff.max().item()
    if max_abs <= 1e-2:
        return

    rmse = torch.sqrt((diff.flatten() ** 2).mean()).item()
    base = torch.sqrt((expected.float().flatten() ** 2).mean()).item()
    ratio = rmse / max(base, 1e-8)
    assert ratio < 0.05, f"{name} max_abs={max_abs:.6f} rmse_ratio={ratio:.6f}"


def _inv_tril_inplace(a):
    assert a.shape[-2] == a.shape[-1]
    chunk_size = a.shape[-1]
    for i in range(1, chunk_size):
        row = a[..., i, :i].clone()
        sub = a[..., :i, :i].clone()
        a[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    eye = torch.eye(chunk_size, dtype=a.dtype, device=a.device)
    return a + eye


def _chunk_gated_delta_rule_native(q, k, v, g, beta, initial_state=None, output_final_state=False):
    initial_dtype = q.dtype
    q, k, v, beta, g = [x.transpose(1, 2).contiguous().float() for x in (q, k, v, beta, g)]

    batch_size, num_heads, seq_len, head_dim = k.shape
    pad_size = (CHUNK_SIZE - seq_len % CHUNK_SIZE) % CHUNK_SIZE
    q = F.pad(q, (0, 0, 0, pad_size))
    k = F.pad(k, (0, 0, 0, pad_size))
    v = F.pad(v, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    padded_len = seq_len + pad_size

    q = q * (head_dim ** -0.5)
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)

    q, k, v, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, -1, CHUNK_SIZE, head_dim) for x in (q, k, v, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, -1, CHUNK_SIZE)

    mask_diag = torch.triu(torch.ones(CHUNK_SIZE, CHUNK_SIZE, dtype=torch.bool, device=q.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ k.transpose(-1, -2)) * decay_mask).masked_fill(mask_diag, 0)
    attn = _inv_tril_inplace(attn)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    if initial_state is None:
        last_state = torch.zeros(batch_size, num_heads, head_dim, head_dim, dtype=value.dtype, device=value.device)
    else:
        last_state = initial_state.to(value)

    out = torch.zeros_like(value)
    mask_strict = torch.triu(torch.ones(CHUNK_SIZE, CHUNK_SIZE, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(padded_len // CHUNK_SIZE):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask_strict, 0)
        v_prime = k_cumdecay[:, :, i] @ last_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_state
        out[:, :, i] = attn_inter + attn @ v_new
        last_state = (
            last_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    final_state = last_state if output_final_state else None
    out = out.reshape(batch_size, num_heads, -1, head_dim)[:, :, :seq_len]
    return out.transpose(1, 2).contiguous().to(initial_dtype), final_state


def _native_reference(q, k, v, g, beta, cu_seqlens=None, initial_state=None, output_final_state=False):
    if q.shape[2] != v.shape[2]:
        assert v.shape[2] % q.shape[2] == 0
        group_size = v.shape[2] // q.shape[2]
        q = q.repeat_interleave(group_size, dim=2)
        k = k.repeat_interleave(group_size, dim=2)

    if cu_seqlens is None:
        return _chunk_gated_delta_rule_native(q, k, v, g, beta, initial_state, output_final_state)

    outs = []
    final_states = []
    for seq_idx, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        cur_initial_state = None if initial_state is None else initial_state[seq_idx : seq_idx + 1]
        out, final_state = _chunk_gated_delta_rule_native(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            cur_initial_state,
            output_final_state,
        )
        outs.append(out)
        if output_final_state:
            final_states.append(final_state)
    return torch.cat(outs, dim=1), torch.cat(final_states, dim=0) if output_final_state else None


def _make_inputs(total_tokens, num_value_heads, num_key_heads, seed, dtype=torch.float16):
    torch.manual_seed(seed)
    head_dim = 128
    q = F.normalize(torch.randn(1, total_tokens, num_key_heads, head_dim), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(1, total_tokens, num_key_heads, head_dim), p=2, dim=-1).to(dtype)
    v = torch.randn(1, total_tokens, num_value_heads, head_dim, dtype=dtype)
    g = F.logsigmoid(torch.randn(1, total_tokens, num_value_heads, dtype=torch.float32))
    beta = torch.rand(1, total_tokens, num_value_heads, dtype=dtype)
    return q, k, v, g, beta


def _run_mega(q_cpu, k_cpu, v_cpu, g_cpu, beta_cpu, cu_list=None, initial_state_cpu=None, output_final_state=False):
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    cu = None if cu_list is None else torch.tensor(cu_list, dtype=torch.long, device=device)
    result = custom_ops.mega_chunk_gdn_npu(
        q_cpu.to(device),
        k_cpu.to(device),
        v_cpu.to(device),
        g_cpu.to(device),
        beta_cpu.to(device),
        scale=128 ** -0.5,
        initial_state=None if initial_state_cpu is None else initial_state_cpu.to(device),
        output_final_state=output_final_state,
        cu_seqlens=cu,
    )
    torch_npu.npu.synchronize()
    return result[1].cpu(), None if result[3] is None else result[3].cpu()


@pytest.mark.parametrize(
    ("total_tokens", "cu_list", "num_value_heads", "num_key_heads"),
    [
        pytest.param(129, None, 2, 1, id="single-H2-Hg1"),
        pytest.param(129, None, 4, 2, id="single-H4-Hg2"),
        pytest.param(129, None, 6, 2, id="single-H6-Hg2"),
        pytest.param(129, None, 16, 4, id="single-H16-Hg4"),
        pytest.param(256, [0, 96, 128, 256], 32, 8, id="varlen-H32-Hg8"),
        pytest.param(512, [0, 96, 128, 512], 48, 16, id="long-varlen-H48-Hg16"),
    ],
)
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_mega_chunk_gdn_e2e(total_tokens, cu_list, num_value_heads, num_key_heads, compute_dtype):
    q, k, v, g, beta = _make_inputs(
        total_tokens, num_value_heads, num_key_heads, seed=0, dtype=compute_dtype
    )
    actual, _ = _run_mega(q, k, v, g, beta, cu_list)
    expected, _ = _native_reference(q, k, v, g, beta, cu_list)
    assert actual.dtype == compute_dtype
    _assert_close("mega_vs_native", actual, expected)


@pytest.mark.parametrize(
    ("total_tokens", "cu_list", "num_value_heads", "num_key_heads"),
    [
        pytest.param(129, None, 16, 4, id="single-H16-Hg4"),
        pytest.param(256, [0, 96, 128, 256], 64, 16, id="varlen-H64-Hg16"),
    ],
)
@pytest.mark.parametrize("state_kind", ["zero", "random"])
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_mega_chunk_gdn_initial_state(
    total_tokens, cu_list, num_value_heads, num_key_heads, state_kind, compute_dtype
):
    q, k, v, g, beta = _make_inputs(
        total_tokens, num_value_heads, num_key_heads, seed=1, dtype=compute_dtype
    )
    num_sequences = 1 if cu_list is None else len(cu_list) - 1
    if state_kind == "zero":
        h0 = torch.zeros(num_sequences, num_value_heads, 128, 128, dtype=compute_dtype)
    else:
        h0 = (0.1 * torch.randn(num_sequences, num_value_heads, 128, 128)).to(compute_dtype)

    actual, actual_final_state = _run_mega(q, k, v, g, beta, cu_list, h0, output_final_state=True)
    expected, expected_final_state = _native_reference(q, k, v, g, beta, cu_list, h0, output_final_state=True)
    _assert_close(f"mega_vs_native_{state_kind}", actual, expected)
    _assert_close(f"mega_final_state_vs_native_{state_kind}", actual_final_state, expected_final_state)


@pytest.mark.parametrize(("num_value_heads", "num_key_heads"), SUPPORTED_HEAD_CONFIGS)
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_mega_chunk_gdn_supported_head_configs(num_value_heads, num_key_heads, compute_dtype):
    total_tokens = 129
    cu_list = [0, 64, total_tokens]
    q, k, v, g, beta = _make_inputs(
        total_tokens, num_value_heads, num_key_heads, seed=2, dtype=compute_dtype
    )
    h0 = (0.05 * torch.randn(len(cu_list) - 1, num_value_heads, 128, 128)).to(compute_dtype)

    actual, actual_final_state = _run_mega(q, k, v, g, beta, cu_list, h0, output_final_state=True)
    expected, expected_final_state = _native_reference(q, k, v, g, beta, cu_list, h0, output_final_state=True)
    _assert_close(f"mega_all_configs_H{num_value_heads}_Hg{num_key_heads}", actual, expected)
    _assert_close(
        f"mega_all_configs_final_state_H{num_value_heads}_Hg{num_key_heads}",
        actual_final_state,
        expected_final_state,
    )


def test_mega_chunk_gdn_prefill_warmup_h4_hg2_smoke():
    total_tokens = 8192
    q, k, v, g, beta = _make_inputs(total_tokens, 4, 2, seed=3)

    out, final_state = _run_mega(q, k, v, g, beta, output_final_state=True)

    assert out.shape == (1, total_tokens, 4, 128)
    assert final_state.shape == (1, 4, 128, 128)
    assert torch.isfinite(out.float()).all()
    assert torch.isfinite(final_state.float()).all()


def test_mega_chunk_gdn_empty_seq_and_padded_valid_schedule():
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    # 1) Batch with an empty sequence [0, 128, 128, 256]
    q, k, v, g, beta = _make_inputs(256, 4, 2, seed=11, dtype=torch.float16)
    cu_list = [0, 128, 128, 256]
    h0 = (0.05 * torch.randn(3, 4, 128, 128)).to(torch.float16)
    actual, actual_fs = _run_mega(q, k, v, g, beta, cu_list, h0, output_final_state=True)
    exp0, exp_fs0 = _native_reference(q[:, :128], k[:, :128], v[:, :128], g[:, :128], beta[:, :128], None, h0[0:1], True)
    exp2, exp_fs2 = _native_reference(q[:, 128:], k[:, 128:], v[:, 128:], g[:, 128:], beta[:, 128:], None, h0[2:3], True)
    _assert_close("empty_seq_out_0", actual[:, :128], exp0)
    _assert_close("empty_seq_out_2", actual[:, 128:], exp2)
    _assert_close("empty_seq_fs_0", actual_fs[0:1], exp_fs0)
    _assert_close("empty_seq_fs_1_passthrough", actual_fs[1:2], h0[1:2].float())
    _assert_close("empty_seq_fs_2", actual_fs[2:3], exp_fs2)

    # 2) Static padded token buffer: total_tokens=512, active cu_seqlens=[0, 64], num_matrices=1*H
    qp, kp, vp, gp, bp = _make_inputs(512, 4, 2, seed=12, dtype=torch.float16)
    out_pad, fs_pad = _run_mega(qp, kp, vp, gp, bp, [0, 64], output_final_state=True)
    exp_pad, exp_fs_pad = _native_reference(qp[:, :64], kp[:, :64], vp[:, :64], gp[:, :64], bp[:, :64], None, None, True)
    _assert_close("padded_64_out", out_pad[:, :64], exp_pad)
    _assert_close("padded_64_fs", fs_pad, exp_fs_pad)


def test_mega_chunk_gdn_rejects_mismatched_num_matrices_and_malformed_cu_seqlens():
    custom_ops_lib = pytest.importorskip("custom_ops_lib")
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)

    num_heads = 4
    num_key_heads = 2
    mask_lower, mask_full = custom_ops._mega_get_masks(device)
    minus_id = custom_ops._mega_get_minus_identity(device, torch.float16)

    # A) Host tiling rejection: num_matrices exceeds tight upper bound for (total_tokens=128, B=1) or non-multiple of H
    q_s, k_s, v_s, g_s, b_s = [t.to(device) for t in _make_inputs(128, num_heads, num_key_heads, seed=21)]
    cu_s = torch.tensor([0, 64], dtype=torch.int32, device=device)
    h0_s = torch.zeros(1, num_heads, 128, 128, dtype=torch.float16, device=device)
    for bad_num_matrices in (2048, 16 * num_heads, num_heads + 1):
        with pytest.raises(RuntimeError):
            custom_ops_lib.mega_chunk_gdn(
                q_s, k_s, v_s, g_s, b_s, mask_lower, mask_full, minus_id, cu_s, h0_s, bad_num_matrices, False
            )

    # B) Kernel runtime defense: total_tokens=2048 allows 16 chunks at shape-only tiling,
    #    while runtime cu_seqlens=[0, 64] only covers 1 chunk (backed by adjacent enticing GM values).
    total_tokens = 2048
    q, k, v, g, beta = [t.to(device) for t in _make_inputs(total_tokens, num_heads, num_key_heads, seed=22)]
    h0 = torch.zeros(1, num_heads, 128, 128, dtype=torch.float16, device=device)
    cu_backing = torch.tensor(
        [0, 64] + [64 + 128 * i for i in range(1, 20)], dtype=torch.int32, device=device
    )
    cu_view = cu_backing[:2]  # contiguous 2-element view [0, 64] followed in GM by enticing offsets

    for bad_cu in (
        cu_view,  # 1 chunk in cu_seqlens vs 16 chunks in num_matrices
        torch.tensor([-64, 1984], dtype=torch.int32, device=device),  # negative start
        torch.tensor([0, 4096], dtype=torch.int32, device=device),  # exceeds total_tokens
    ):
        outputs = custom_ops_lib.mega_chunk_gdn(
            q, k, v, g, beta, mask_lower, mask_full, minus_id, bad_cu, h0, 16 * num_heads, False
        )
        torch_npu.npu.synchronize()
        # a_inv, h, final_state are zero-initialized in RegisterOps; kernel early-return must leave them all zeros
        assert torch.count_nonzero(outputs[6]).item() == 0
        assert torch.count_nonzero(outputs[9]).item() == 0
        assert torch.count_nonzero(outputs[11]).item() == 0

    # Non-monotonic cu_seqlens with B=2
    h0_b2 = torch.zeros(2, num_heads, 128, 128, dtype=torch.float16, device=device)
    bad_nonmono = torch.tensor([0, 256, 128], dtype=torch.int32, device=device)
    outputs_nm = custom_ops_lib.mega_chunk_gdn(
        q, k, v, g, beta, mask_lower, mask_full, minus_id, bad_nonmono, h0_b2, 16 * num_heads, False
    )
    torch_npu.npu.synchronize()
    assert torch.count_nonzero(outputs_nm[6]).item() == 0
    assert torch.count_nonzero(outputs_nm[9]).item() == 0

    # C) Subsequent valid launch on the same stream must still produce exact reference results
    valid_cu = torch.tensor([0, 2048], dtype=torch.int32, device=device)
    valid_outputs = custom_ops_lib.mega_chunk_gdn(
        q * (128 ** -0.5), k, v, g, beta, mask_lower, mask_full, minus_id, valid_cu, h0, 16 * num_heads, False
    )
    torch_npu.npu.synchronize()
    expected, _ = _native_reference(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), [0, 2048])
    _assert_close("post_invalid_recovery", valid_outputs[0].cpu(), expected)


def test_mega_chunk_gdn_npugraph_replay_tampering_and_recovery():
    if not hasattr(torch_npu.npu, "NPUGraph"):
        pytest.skip("torch_npu.npu.NPUGraph is unavailable")
    custom_ops_lib = pytest.importorskip("custom_ops_lib")
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)

    total_tokens = 512
    num_heads = 4
    num_key_heads = 2
    num_matrices = 4 * num_heads
    q, k, v, g, beta = [t.to(device) for t in _make_inputs(total_tokens, num_heads, num_key_heads, seed=25)]
    q_scaled = q * (128 ** -0.5)
    h0 = torch.zeros(2, num_heads, 128, 128, dtype=torch.float16, device=device)
    mask_lower, mask_full = custom_ops._mega_get_masks(device)
    minus_id = custom_ops._mega_get_minus_identity(device, torch.float16)
    cu_cap = torch.tensor([0, 256, 512], dtype=torch.int32, device=device)

    # Warmup before capture
    _ = custom_ops_lib.mega_chunk_gdn(
        q_scaled, k, v, g, beta, mask_lower, mask_full, minus_id, cu_cap, h0, num_matrices, False
    )
    torch_npu.npu.synchronize()

    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        captured_out = custom_ops_lib.mega_chunk_gdn(
            q_scaled, k, v, g, beta, mask_lower, mask_full, minus_id, cu_cap, h0, num_matrices, False
        )
    torch_npu.npu.synchronize()

    expected, _ = _native_reference(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), [0, 256, 512])

    # 1) Valid replay
    graph.replay()
    torch_npu.npu.synchronize()
    _assert_close("npugraph_valid_replay", captured_out[0].cpu(), expected)

    # 2) Tamper device-resident cu_seqlens without retiling and replay
    for bad in ([0, 32, 64], [0, 384, 128], [-16, 256, 512], [0, 256, 2048]):
        captured_out[0].zero_()
        captured_out[6].zero_()
        cu_cap.copy_(torch.tensor(bad, dtype=torch.int32, device=device))
        graph.replay()
        torch_npu.npu.synchronize()
        assert torch.count_nonzero(captured_out[0]).item() == 0
        assert torch.count_nonzero(captured_out[6]).item() == 0

    # 3) Restore valid cu_seqlens and replay again
    cu_cap.copy_(torch.tensor([0, 256, 512], dtype=torch.int32, device=device))
    graph.replay()
    torch_npu.npu.synchronize()
    _assert_close("npugraph_restored_replay", captured_out[0].cpu(), expected)
