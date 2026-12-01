"""Zero-copy paged-KV Mega GDN Decode & Prefill operators for Ascend NPU."""
from __future__ import annotations

from collections import Counter
import os
import torch

from ._bootstrap import bootstrap_opp_env, get_opapi_lib_path

CALLS: Counter[str] = Counter()
MODE = "xllmops_paged_kv"

_INITIALIZED = False
_EXT = None
_MASKS: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_DECODE_WS: dict[torch.device, torch.Tensor] = {}
_PREFILL_WS: dict[torch.device, torch.Tensor] = {}
_DECODE_SCRATCH: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PREFILL_OUT: dict[tuple[torch.device, int], torch.Tensor] = {}
_ONES_CACHE: dict[torch.device, torch.Tensor] = {}
_NEG_ONE: dict[torch.device, torch.Tensor] = {}


def _ensure_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _ensure_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32:
        return t if t.is_contiguous() else t.contiguous()
    return t.to(torch.int32).contiguous()


def get_neg_one_i32(device: torch.device) -> torch.Tensor:
    t = _NEG_ONE.get(device)
    if t is None:
        t = torch.tensor(-1, dtype=torch.int32, device=device)
        _NEG_ONE[device] = t
    return t


def initialize():
    global _INITIALIZED, _EXT
    if _INITIALIZED and _EXT is not None:
        return _EXT
    bootstrap_opp_env()
    opapi_so = os.environ.get("XLLM_GDN_OPAPI_SO") or str(get_opapi_lib_path())
    if not os.path.isfile(opapi_so):
        raise FileNotFoundError(f"xllm_ops custom opapi library not found: {opapi_so}")
    from . import _gdn_ext  # type: ignore

    _gdn_ext.initialize(opapi_so)
    _EXT = _gdn_ext
    _INITIALIZED = True
    return _EXT


def is_available() -> bool:
    try:
        initialize()
        return True
    except Exception:
        return False


def get_stats() -> dict[str, int]:
    return dict(CALLS)


def reset_stats() -> None:
    CALLS.clear()


def _get_masks(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = _MASKS.get(device)
    if m is None:
        idx = torch.arange(128, device=device)
        mask_lower = (idx[:, None] > idx[None, :]).to(torch.float32).contiguous()
        mask_full = (idx[:, None] >= idx[None, :]).to(torch.float32).contiguous()
        minus_identity = (-torch.eye(128, dtype=torch.bfloat16, device=device)).contiguous()
        m = (mask_lower, mask_full, minus_identity)
        _MASKS[device] = m
    return m


def _get_decode_ws(device: torch.device) -> torch.Tensor:
    ws = _DECODE_WS.get(device)
    if ws is None:
        ws = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=device)
        _DECODE_WS[device] = ws
    return ws


def _get_prefill_ws(device: torch.device, min_bytes: int = 160 * 1024 * 1024) -> torch.Tensor:
    ws = _PREFILL_WS.get(device)
    if ws is None or ws.numel() < min_bytes:
        ws = torch.empty((min_bytes,), dtype=torch.uint8, device=device)
        _PREFILL_WS[device] = ws
    return ws


def _get_decode_scratch(
    device: torch.device, max_tokens: int, conv_dim: int, nv: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Fixed cap >= 256 tokens (32*8) so ACLGraph capture never allocates.
    cap = max(256, max_tokens)
    key = (device, conv_dim, nv)
    entry = _DECODE_SCRATCH.get(key)
    if entry is None or entry[0].shape[0] < cap:
        conv_scratch = torch.empty((cap, conv_dim), dtype=torch.bfloat16, device=device)
        out_scratch = torch.empty((cap, nv, 128), dtype=torch.bfloat16, device=device)
        entry = (conv_scratch, out_scratch)
        _DECODE_SCRATCH[key] = entry
    return entry[0][:max_tokens], entry[1][:max_tokens]


def _get_prefill_out(device: torch.device, rows: int, nv: int) -> torch.Tensor:
    key = (device, nv)
    buf = _PREFILL_OUT.get(key)
    if buf is None or buf.shape[0] < rows:
        cap = max(rows, 8320)
        buf = torch.empty((cap, nv, 128), dtype=torch.bfloat16, device=device)
        _PREFILL_OUT[key] = buf
    return buf[:rows]


def _get_ones_i32(device: torch.device, n: int) -> torch.Tensor:
    cap = max(64, n)
    t = _ONES_CACHE.get(device)
    if t is None or t.numel() < cap:
        t = torch.ones((cap,), dtype=torch.int32, device=device)
        _ONES_CACHE[device] = t
    return t[:n]


def prepare_device(device: torch.device, conv_dim: int = 2560, nv: int = 12) -> None:
    """Pre-initialize extension & persistent scratch buffers before ACLGraph capture."""
    initialize()
    _get_masks(device)
    _get_decode_ws(device)
    _get_prefill_ws(device)
    _get_decode_scratch(device, 256, conv_dim, nv)
    _get_ones_i32(device, 64)
    get_neg_one_i32(device)


def mega_gdn_paged_decode(
    qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias_f32: torch.Tensor,
    ssm_state: torch.Tensor,
    pages: torch.Tensor,
    starts: torch.Tensor,
    accepted: torch.Tensor | None,
    norm_weight: torch.Tensor,
    global_null: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = initialize()
    device = qkv.device
    rows, conv_dim = qkv.shape
    nv = z.shape[1]
    ws = _get_decode_ws(device)
    conv_scratch, out_scratch = _get_decode_scratch(device, rows, conv_dim, nv)
    dst = out_scratch if out is None else out
    if accepted is None:
        accepted = _get_ones_i32(device, pages.shape[0])
    ext.mega_gdn_paged_decode(
        _ensure_contig(qkv),
        _ensure_contig(z),
        _ensure_contig(b),
        _ensure_contig(a),
        _ensure_contig(conv_weight),
        conv_state,
        _ensure_contig(a_log),
        _ensure_contig(dt_bias_f32),
        ssm_state,
        _ensure_i32_contig(pages),
        _ensure_i32_contig(starts),
        _ensure_i32_contig(accepted),
        _ensure_contig(norm_weight),
        conv_scratch,
        dst,
        ws,
        bool(global_null),
    )
    CALLS["paged_decode"] += 1
    return dst


def mega_gdn_paged_prefill(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias_f32: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    norm_weight: torch.Tensor,
    num_matrices: int,
    global_null: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = initialize()
    device = mixed_qkv.device
    rows = mixed_qkv.shape[0]
    nv = z.shape[1]
    mask_lower, mask_full, minus_identity = _get_masks(device)
    est_ws = max(160 * 1024 * 1024, (min(rows, 8192) * nv * 128 * 2) * 5 + 32 * 1024 * 1024)
    ws = _get_prefill_ws(device, est_ws)
    dst = _get_prefill_out(device, rows, nv) if out is None else out
    r_idx = _ensure_i32_contig(read_indices)
    w_idx = _ensure_i32_contig(write_indices)
    ext.mega_gdn_paged_prefill(
        _ensure_contig(mixed_qkv),
        _ensure_contig(b),
        _ensure_contig(a),
        _ensure_contig(z),
        _ensure_contig(conv_weight),
        conv_state,
        _ensure_contig(a_log),
        _ensure_contig(dt_bias_f32),
        r_idx,
        w_idx,
        r_idx,
        w_idx,
        ssm_state,
        mask_lower,
        mask_full,
        minus_identity,
        _ensure_i32_contig(cu_seqlens),
        _ensure_contig(norm_weight),
        dst,
        ws,
        int(num_matrices),
        bool(global_null),
    )
    CALLS["paged_prefill"] += 1
    return dst
