#!/usr/bin/env python3
"""Comprehensive regression suite for the 12 Qwen3.5 / MoE / Cascade / CATCCOS+ACLSHMEM ACLNN ops.

Execution modes on Ascend 910B / 910_93:
  1. Single-NPU accuracy + edge-case + negative-contract tests (all 10 compute ops + P2P host contracts):
       python3 test_xllm_qwen35_ops.py --mode single --device 0
  2. Direct-IPC Key 1 TP2 tests (non-null peer_ipc via aclrtDeviceEnablePeerAccess on 2 devices):
       python3 test_xllm_qwen35_ops.py --mode ipc --devices 0,1
  3. ACLSHMEM Key 2 multi-NPU tests (TP2 / TP4 / TP8):
       python3 test_xllm_qwen35_ops.py --mode multi --devices 0,1
       python3 test_xllm_qwen35_ops.py --mode multi --devices 0,1,2,3
"""

import argparse
import ctypes
import glob
import math
import os
import threading
from typing import List, Optional, Sequence, Tuple

import torch
import torch_npu

# ACL data types
ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT32 = 3
ACL_UINT8 = 4
ACL_INT64 = 9
ACL_BF16 = 27
ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

AR_PEER_STRIDE_BYTES = 4227072   # 4 MiB data + 32 KiB flags
AG_PEER_STRIDE_BYTES = 33562624  # 32 MiB data + 8 KiB flags

# ACLSHMEM public ABI constants (third_party/shmem/include/host/shmem_host_def.h)
ACLSHMEM_MAX_IP_PORT_LEN = 64
ACLSHMEMX_INIT_WITH_DEFAULT = 1
ACLSHMEM_DATA_OP_MTE = 1
ACLSHMEM_DEFAULT_TIMEOUT = 120


def _find_opapi_so() -> str:
    env_path = os.environ.get("XLLM_OPAPI_SO", "")
    if env_path and os.path.isfile(env_path):
        return env_path
    opp_paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")
    for root in opp_paths:
        cand = os.path.join(root, "op_api", "lib", "libcust_opapi.so")
        if os.path.isfile(cand):
            return cand
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0")
    cand = os.path.join(ascend_home, "opp", "vendors", "custom_xllm_math", "op_api", "lib", "libcust_opapi.so")
    if os.path.isfile(cand):
        return cand
    raise FileNotFoundError("Cannot locate libcust_opapi.so; set ASCEND_CUSTOM_OPP_PATH or XLLM_OPAPI_SO")


def _find_shmem_so() -> Optional[str]:
    env_path = os.environ.get("XLLM_SHMEM_SO", "")
    if env_path and os.path.isfile(env_path):
        return env_path
    opp_paths = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if p]
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0")
    search_roots = opp_paths + [os.path.join(ascend_home, "opp", "vendors", "custom_xllm_math")]
    for root in search_roots:
        for rel in ("shmem/lib/libshmem.so", "../shmem/lib/libshmem.so"):
            cand = os.path.normpath(os.path.join(root, rel))
            if os.path.isfile(cand):
                return cand
        cands = [c for c in sorted(glob.glob(os.path.join(root, "shmem", "*", "lib", "libshmem.so"))) if os.path.isfile(c)]
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            soc_hint = os.environ.get("SOC_VERSION", "").lower()
            if not soc_hint:
                try:
                    sv = torch_npu._C._npu_get_soc_version()
                    soc_hint = "910b" if sv <= 250 else ("950" if sv == 260 else "910_93")
                except Exception:
                    soc_hint = ""
            matched = [c for c in cands if soc_hint and soc_hint in os.path.basename(os.path.dirname(os.path.dirname(c))).lower()]
            if len(matched) == 1:
                return matched[0]
            raise RuntimeError(f"Ambiguous per-SoC libshmem.so matches {cands}; set XLLM_SHMEM_SO explicitly")
    return None


class AclnnRunner:
    def __init__(self, opapi_path: Optional[str] = None):
        self.libopapi = ctypes.CDLL(opapi_path or _find_opapi_so(), mode=ctypes.RTLD_GLOBAL)
        self.libnnopbase = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)
        self.libacl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)

        self.libnnopbase.aclCreateTensor.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
        ]
        self.libnnopbase.aclCreateTensor.restype = ctypes.c_void_p
        self.libnnopbase.aclDestroyTensor.argtypes = [ctypes.c_void_p]
        self.libnnopbase.aclDestroyTensor.restype = ctypes.c_int

        self.libacl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        self.libacl.aclrtMalloc.restype = ctypes.c_int
        self.libacl.aclrtFree.argtypes = [ctypes.c_void_p]
        self.libacl.aclrtFree.restype = ctypes.c_int
        self.libacl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        self.libacl.aclrtMemset.restype = ctypes.c_int
        self.libacl.aclrtDeviceEnablePeerAccess.argtypes = [ctypes.c_int32, ctypes.c_uint32]
        self.libacl.aclrtDeviceEnablePeerAccess.restype = ctypes.c_int

        self._ws_ptr = ctypes.c_void_p(0)
        self._ws_cap = 0

    @staticmethod
    def _dtype_to_acl(dtype: torch.dtype) -> int:
        if dtype == torch.bfloat16:
            return ACL_BF16
        if dtype == torch.float32:
            return ACL_FLOAT
        if dtype == torch.float16:
            return ACL_FLOAT16
        if dtype == torch.int32:
            return ACL_INT32
        if dtype == torch.int64:
            return ACL_INT64
        if dtype == torch.uint8:
            return ACL_UINT8
        raise ValueError(f"Unsupported dtype: {dtype}")

    def make_tensor(self, t: Optional[torch.Tensor]) -> ctypes.c_void_p:
        if t is None:
            return ctypes.c_void_p(0)
        t = t.contiguous()
        shape = list(t.shape)
        strides = list(t.stride())
        ndim = len(shape)
        c_shape = (ctypes.c_int64 * ndim)(*shape)
        c_stride = (ctypes.c_int64 * ndim)(*strides)
        ptr = self.libnnopbase.aclCreateTensor(
            c_shape, ndim, self._dtype_to_acl(t.dtype),
            c_stride, 0, ACL_FORMAT_ND,
            c_shape, ndim, ctypes.c_void_p(t.data_ptr()),
        )
        assert ptr, f"aclCreateTensor failed for shape={shape}, dtype={t.dtype}"
        return ctypes.c_void_p(ptr)

    def make_raw_tensor(
        self,
        shape: Sequence[int],
        acl_dtype: int,
        data_ptr: int,
        acl_format: int = ACL_FORMAT_ND,
        storage_shape: Optional[Sequence[int]] = None,
    ) -> ctypes.c_void_p:
        ndim = len(shape)
        strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        c_shape = (ctypes.c_int64 * ndim)(*shape)
        c_stride = (ctypes.c_int64 * ndim)(*strides)
        s_shape = list(storage_shape) if storage_shape is not None else list(shape)
        c_sshape = (ctypes.c_int64 * len(s_shape))(*s_shape)
        ptr = self.libnnopbase.aclCreateTensor(
            c_shape, ndim, acl_dtype,
            c_stride, 0, acl_format,
            c_sshape, len(s_shape), ctypes.c_void_p(data_ptr),
        )
        assert ptr, f"aclCreateTensor failed for raw shape={shape}, storage={s_shape}, fmt={acl_format}"
        return ctypes.c_void_p(ptr)

    def make_nz_tensor(self, t_nz: torch.Tensor, use_4d_storage: bool = False) -> ctypes.c_void_p:
        """Wrap a 3D [E, D1, D2] FRACTAL_NZ tensor with explicit 5D/4D physical NZ storage shape."""
        assert t_nz.ndim == 3 and (t_nz.shape[1] % 16 == 0) and (t_nz.shape[2] % 16 == 0)
        e, d1, d2 = int(t_nz.shape[0]), int(t_nz.shape[1]), int(t_nz.shape[2])
        s_shape = [e, d2 // 16, d1, 16] if use_4d_storage else [e, d2 // 16, d1 // 16, 16, 16]
        return self.make_raw_tensor(
            [e, d1, d2], self._dtype_to_acl(t_nz.dtype), t_nz.data_ptr(),
            acl_format=ACL_FORMAT_FRACTAL_NZ, storage_shape=s_shape,
        )

    def destroy_tensors(self, ptrs: Sequence[ctypes.c_void_p]) -> None:
        for p in ptrs:
            if p and p.value:
                self.libnnopbase.aclDestroyTensor(p)

    def _ensure_ws(self, size: int) -> ctypes.c_void_p:
        if size == 0:
            return ctypes.c_void_p(0)
        if size > self._ws_cap:
            if self._ws_ptr.value:
                self.libacl.aclrtFree(self._ws_ptr)
                self._ws_ptr = ctypes.c_void_p(0)
            rc = self.libacl.aclrtMalloc(ctypes.byref(self._ws_ptr), size, 0)
            assert rc == 0, f"aclrtMalloc({size}) failed with {rc}"
            self._ws_cap = size
        return self._ws_ptr

    def call(
        self,
        op_name: str,
        args: Sequence[Tuple[str, object]],
        expect_fail: bool = False,
        stream_ptr: Optional[int] = None,
    ) -> int:
        """Invoke aclnn<op_name>GetWorkspaceSize + aclnn<op_name>."""
        get_ws = getattr(self.libopapi, f"{op_name}GetWorkspaceSize")
        exec_fn = getattr(self.libopapi, op_name)

        c_args = []
        c_types = []
        owned_tensors: List[ctypes.c_void_p] = []
        for kind, val in args:
            if kind == "t":
                tp = self.make_tensor(val)
                owned_tensors.append(tp)
                c_args.append(tp)
                c_types.append(ctypes.c_void_p)
            elif kind == "raw":
                c_args.append(val)
                c_types.append(ctypes.c_void_p)
            elif kind == "i64":
                c_args.append(ctypes.c_int64(int(val)))
                c_types.append(ctypes.c_int64)
            elif kind == "f64":
                c_args.append(ctypes.c_double(float(val)))
                c_types.append(ctypes.c_double)
            else:
                raise ValueError(f"Unknown arg kind: {kind}")

        ws_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(0)
        get_ws.argtypes = c_types + [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)]
        get_ws.restype = ctypes.c_int

        try:
            rc = get_ws(*c_args, ctypes.byref(ws_size), ctypes.byref(executor))
            if expect_fail:
                assert rc != 0, f"{op_name}GetWorkspaceSize unexpectedly succeeded (expected contract failure)"
                return rc
            assert rc == 0, f"{op_name}GetWorkspaceSize failed with status={rc}"

            ws_ptr = self._ensure_ws(ws_size.value)
            if stream_ptr is None:
                stream_ptr = torch.npu.current_stream().npu_stream
            exec_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
            exec_fn.restype = ctypes.c_int
            rc2 = exec_fn(ws_ptr, ws_size, executor, ctypes.c_void_p(stream_ptr))
            assert rc2 == 0, f"{op_name} execution failed with status={rc2}"
            return 0
        finally:
            self.destroy_tensors(owned_tensors)


def assert_close_bf16(actual: torch.Tensor, ref_f32: torch.Tensor, name: str, atol: float = 2e-2, rtol: float = 2e-2):
    a = actual.float().cpu()
    r = ref_f32.float().cpu()
    assert torch.isfinite(a).all(), f"[{name}] output contains NaN/Inf!"
    diff = (a - r).abs()
    max_abs = diff.max().item()
    rel = (diff / (r.abs() + 1e-5)).max().item()
    ok = torch.allclose(a, r, atol=atol, rtol=rtol)
    assert ok, f"[{name}] mismatch: max_abs={max_abs:.6f}, max_rel={rel:.6f} (atol={atol}, rtol={rtol})"
    print(f"  [PASS] {name}: max_abs={max_abs:.6f}")


# ==============================================================================
# Single-NPU Positive + Edge-Case + Negative Contract Checks
# ==============================================================================

def check_gamma_add_rms_norm(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmGammaAddRmsNorm ...")
    for T in (1, 17, 64):
        x = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev)
        res = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev)
        gamma = torch.randn((2048,), dtype=torch.bfloat16, device=dev) * 0.1
        y = torch.empty_like(x)
        res_out = torch.empty_like(x)
        eps = 1e-6
        runner.call("aclnnXllmGammaAddRmsNorm", [
            ("t", x), ("t", res), ("t", gamma), ("f64", eps), ("t", y), ("t", res_out),
        ])
        torch.npu.synchronize()

        s = x.float() + res.float()
        r_ref = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps) * (gamma.float() + 1.0)
        assert_close_bf16(res_out, s, f"GammaAddRmsNorm(T={T}).residual_out")
        assert_close_bf16(y, r_ref, f"GammaAddRmsNorm(T={T}).y")

    # T=0 no-op compatibility
    z_x = torch.empty((0, 2048), dtype=torch.bfloat16, device=dev)
    gamma = torch.randn((2048,), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmGammaAddRmsNorm", [
        ("t", z_x), ("t", z_x), ("t", gamma), ("f64", 1e-6),
        ("t", torch.empty_like(z_x)), ("t", torch.empty_like(z_x)),
    ])
    torch.npu.synchronize()

    # B09 negative: non-multiple-of-2048 last dim must fail
    bad_x = torch.randn((1, 2049), dtype=torch.bfloat16, device=dev)
    bad_res = torch.randn((1, 2049), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmGammaAddRmsNorm", [
        ("t", bad_x), ("t", bad_res), ("t", gamma), ("f64", 1e-6),
        ("t", torch.empty_like(bad_x)), ("t", torch.empty_like(bad_x)),
    ], expect_fail=True)
    print("  [PASS] GammaAddRmsNorm T=0 & B09 negative contract")


def check_split_ba_and_qkvzba(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmSplitBa & aclnnXllmSplitQkvzba ...")
    for T in (0, 1, 33):
        ba = torch.randn((T, 32), dtype=torch.bfloat16, device=dev)
        b = torch.empty((T, 16), dtype=torch.bfloat16, device=dev)
        a = torch.empty((T, 16), dtype=torch.bfloat16, device=dev)
        runner.call("aclnnXllmSplitBa", [("t", ba), ("t", b), ("t", a)])
        torch.npu.synchronize()
        if T > 0:
            assert torch.equal(b.cpu(), ba[:, :16].cpu())
            assert torch.equal(a.cpu(), ba[:, 16:32].cpu())
    bad_ba = torch.randn((4, 30), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmSplitBa", [
        ("t", bad_ba),
        ("t", torch.empty((4, 16), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 16), dtype=torch.bfloat16, device=dev)),
    ], expect_fail=True)
    print("  [PASS] SplitBa accuracy (incl. T=0) & B08 negative contract")

    for stride_cols in (6176, 6272):
        T = 13
        fused = torch.randn((T, stride_cols), dtype=torch.bfloat16, device=dev)
        qkv = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        z = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
        b = torch.empty((T, 16), dtype=torch.bfloat16, device=dev)
        a = torch.empty((T, 16), dtype=torch.bfloat16, device=dev)
        runner.call("aclnnXllmSplitQkvzba", [("t", fused), ("t", qkv), ("t", z), ("t", b), ("t", a)])
        torch.npu.synchronize()
        assert torch.equal(qkv.cpu(), fused[:, :4096].cpu())
        assert torch.equal(z.cpu(), fused[:, 4096:6144].cpu())
        assert torch.equal(b.cpu(), fused[:, 6144:6160].cpu())
        assert torch.equal(a.cpu(), fused[:, 6160:6176].cpu())
    bad_f = torch.randn((4, 6000), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmSplitQkvzba", [
        ("t", bad_f),
        ("t", torch.empty((4, 4096), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 2048), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 16), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 16), dtype=torch.bfloat16, device=dev)),
    ], expect_fail=True)
    print("  [PASS] SplitQkvzba accuracy & B08 negative contract")


def check_moe_gating_and_swiglu(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmMoeGatingTopk8 & aclnnXllmMoeSwigluGating ...")
    T = 16
    # Deterministic tie-free logits: clearly separated top-8 experts per row so BF16 has zero boundary ties
    torch.manual_seed(42)
    logits = (torch.randn((T, 256), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
    for t in range(T):
        top8_cols = [(t * 17 + k * 29) % 256 for k in range(8)]
        for k, c in enumerate(top8_cols):
            logits[t, c] = 3.0 - 0.15 * k
    out_w = torch.empty((T, 8), dtype=torch.bfloat16, device=dev)
    out_idx = torch.empty((T, 8), dtype=torch.int32, device=dev)
    runner.call("aclnnXllmMoeGatingTopk8", [("t", logits), ("t", out_w), ("t", out_idx)])
    torch.npu.synchronize()
    probs_ref = torch.softmax(logits.float(), dim=-1)
    topw_ref, topi_ref = torch.topk(probs_ref, k=8, dim=-1)
    topw_ref = topw_ref / topw_ref.sum(dim=-1, keepdim=True)
    assert_close_bf16(out_w, topw_ref, "MoeGatingTopk8.weights")
    assert torch.equal(out_idx.cpu(), topi_ref.int().cpu()), "MoeGatingTopk8 ordered expert IDs mismatch!"
    runner.call("aclnnXllmMoeGatingTopk8", [
        ("t", torch.randn((4, 128), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 8), dtype=torch.bfloat16, device=dev)),
        ("t", torch.empty((4, 8), dtype=torch.int32, device=dev)),
    ], expect_fail=True)
    print("  [PASS] MoeGatingTopk8 accuracy & B08 negative contract")

    fused = torch.randn((T, 768), dtype=torch.bfloat16, device=dev) * 0.5
    fused[:, 512:] = logits
    sw_out = torch.empty((T, 256), dtype=torch.bfloat16, device=dev)
    w_out = torch.empty((T, 8), dtype=torch.bfloat16, device=dev)
    i_out = torch.empty((T, 8), dtype=torch.int32, device=dev)
    runner.call("aclnnXllmMoeSwigluGating", [
        ("t", fused), ("i64", 128), ("i64", 256), ("t", sw_out), ("t", w_out), ("t", i_out),
    ])
    torch.npu.synchronize()
    g, u, r = fused[:, :256].float(), fused[:, 256:512].float(), fused[:, 512:].float()
    sw_ref = torch.nn.functional.silu(g) * u
    pr = torch.softmax(r, dim=-1)
    tw, ti = torch.topk(pr, k=8, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    tw = torch.where((ti >= 128) & (ti < 256), tw, torch.zeros_like(tw))
    assert_close_bf16(sw_out, sw_ref, "MoeSwigluGating.swiglu")
    assert_close_bf16(w_out, tw, "MoeSwigluGating.weights_ep2")
    assert torch.equal(i_out.cpu(), ti.int().cpu()), "MoeSwigluGating ordered expert IDs mismatch!"

    runner.call("aclnnXllmMoeSwigluGating", [
        ("t", fused), ("i64", 128), ("i64", 64), ("t", sw_out), ("t", w_out), ("t", i_out),
    ], expect_fail=True)
    runner.call("aclnnXllmMoeSwigluGating", [
        ("t", fused), ("i64", -1), ("i64", 128), ("t", sw_out), ("t", w_out), ("t", i_out),
    ], expect_fail=True)
    print("  [PASS] MoeSwigluGating accuracy & B17 negative contract")


def check_lse_merge(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmLseMergeBshTnd ...")
    T = 12
    o1 = torch.randn((T, 8, 256), dtype=torch.bfloat16, device=dev)
    o2 = torch.randn((T, 8, 256), dtype=torch.bfloat16, device=dev)
    lse1 = torch.randn((8, T), dtype=torch.float32, device=dev)
    lse2 = torch.randn((T, 8), dtype=torch.float32, device=dev)
    gate = torch.randn((T, 8, 256), dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(o1)

    runner.call("aclnnXllmLseMergeBshTnd", [
        ("t", o1), ("t", lse1), ("t", o2), ("t", lse2), ("t", gate), ("t", out),
    ])
    torch.npu.synchronize()
    l1 = lse1.transpose(0, 1).unsqueeze(-1)
    l2 = lse2.unsqueeze(-1)
    m = torch.maximum(l1, l2)
    e1 = torch.exp(l1 - m)
    e2 = torch.exp(l2 - m)
    ref = ((o1.float() * e1 + o2.float() * e2) / (e1 + e2)) * torch.sigmoid(gate.float())
    assert_close_bf16(out, ref, "LseMergeBshTnd(gated)")

    # B14 regression 1: dual -inf must produce finite 0.0 (no NaN)
    lse1_inf = torch.full((8, T), float("-inf"), dtype=torch.float32, device=dev)
    lse2_inf = torch.full((T, 8), float("-inf"), dtype=torch.float32, device=dev)
    out_inf = torch.empty_like(o1)
    runner.call("aclnnXllmLseMergeBshTnd", [
        ("t", o1), ("t", lse1_inf), ("t", o2), ("t", lse2_inf), ("t", None), ("t", out_inf),
    ])
    torch.npu.synchronize()
    assert torch.isfinite(out_inf.float().cpu()).all(), "B14 regression: dual -inf produced NaN/Inf!"
    assert out_inf.float().cpu().abs().max().item() == 0.0, "B14 regression: dual -inf should output exact 0.0!"

    # B14 regression 2: finite extreme lse1 = lse2 = -3e38 must give exact 0.5*o1 + 0.5*o2 (NOT zeroed!)
    lse1_ext = torch.full((8, T), -3e38, dtype=torch.float32, device=dev)
    lse2_ext = torch.full((T, 8), -3e38, dtype=torch.float32, device=dev)
    out_ext = torch.empty_like(o1)
    runner.call("aclnnXllmLseMergeBshTnd", [
        ("t", o1), ("t", lse1_ext), ("t", o2), ("t", lse2_ext), ("t", None), ("t", out_ext),
    ])
    torch.npu.synchronize()
    assert_close_bf16(out_ext, 0.5 * o1.float() + 0.5 * o2.float(), "LseMergeBshTnd(B14 finite -3e38)")

    # B08 negative: swapped lse1 [T, 8] when T != 8 must fail
    runner.call("aclnnXllmLseMergeBshTnd", [
        ("t", o1), ("t", lse2), ("t", o2), ("t", lse2), ("t", None), ("t", out),
    ], expect_fail=True)
    print("  [PASS] LseMergeBshTnd B14 & B08 checks")


def check_moe_combine_shared_gate(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmMoeCombineSharedGate ...")
    T, M = 8, 32
    g2 = torch.randn((M, 2048), dtype=torch.bfloat16, device=dev)
    raw_ids = torch.randint(0, M, (T, 8), dtype=torch.int32, device=dev)
    raw_ids[0, 0] = -raw_ids[0, 0]
    probs = torch.rand((T, 8), dtype=torch.bfloat16, device=dev) * 0.2
    probs[:, 4:] = 0.0
    shared = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev)
    hidden = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev) * 0.1
    gate_w = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev) * 0.1
    out = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)

    runner.call("aclnnXllmMoeCombineSharedGate", [
        ("t", g2), ("t", raw_ids), ("t", probs), ("t", shared), ("t", hidden), ("t", gate_w), ("t", out),
    ])
    torch.npu.synchronize()

    ref = torch.zeros((T, 2048), dtype=torch.float32)
    g2_f = g2.float().cpu()
    ids_c = raw_ids.cpu()
    pr_f = probs.float().cpu()
    for t in range(T):
        for k in range(8):
            w = pr_f[t, k].item()
            if w != 0.0:
                ref[t] += g2_f[abs(int(ids_c[t, k].item()))] * w
    g_scale = torch.sigmoid((hidden.float().cpu() * gate_w.float().cpu()).sum(dim=-1, keepdim=True))
    ref = ref + shared.float().cpu() * g_scale
    assert_close_bf16(out, ref, "MoeCombineSharedGate(full)")

    # EP2 empty-local-routes regression: g2=[0, 2048] with zero probs + shared_out must still work!
    empty_g2 = torch.empty((0, 2048), dtype=torch.bfloat16, device=dev)
    zero_probs = torch.zeros((T, 8), dtype=torch.bfloat16, device=dev)
    out_sh = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmMoeCombineSharedGate", [
        ("t", empty_g2), ("t", raw_ids), ("t", zero_probs), ("t", shared), ("t", None), ("t", None), ("t", out_sh),
    ])
    torch.npu.synchronize()
    assert_close_bf16(out_sh, shared.float(), "MoeCombineSharedGate(g2=[0,2048] + shared_out)")

    # B11 regression: INT32_MIN & OOB row IDs must be skipped while valid routes match FP32 ref!
    adv_ids = raw_ids.clone()
    adv_ids[0, 1] = -2147483648
    adv_ids[0, 2] = M + 999
    adv_out = torch.empty_like(out)
    runner.call("aclnnXllmMoeCombineSharedGate", [
        ("t", g2), ("t", adv_ids), ("t", probs), ("t", None), ("t", None), ("t", None), ("t", adv_out),
    ])
    torch.npu.synchronize()
    adv_ref = torch.zeros((T, 2048), dtype=torch.float32)
    adv_ids_c = adv_ids.cpu()
    for t in range(T):
        for k in range(8):
            w = pr_f[t, k].item()
            if w == 0.0:
                continue
            rid = abs(int(adv_ids_c[t, k].item()))
            if rid < M:
                adv_ref[t] += g2_f[rid] * w
    assert_close_bf16(adv_out, adv_ref, "MoeCombineSharedGate(B11 INT32_MIN/OOB skip)")

    # B13 negative: partial optional combo must fail
    runner.call("aclnnXllmMoeCombineSharedGate", [
        ("t", g2), ("t", raw_ids), ("t", probs), ("t", shared), ("t", hidden), ("t", None), ("t", out),
    ], expect_fail=True)
    print("  [PASS] MoeCombineSharedGate B11/B13/empty-g2 checks")


def check_split_qkv_rmsnorm_mrope(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmSplitQkvRmsnormMrope ...")
    T, nq, nkv = 9, 8, 1
    row_cols = (2 * nq + 2 * nkv) * 256
    qkvg = torch.randn((T, row_cols), dtype=torch.bfloat16, device=dev) * 0.5
    qw = torch.randn((256,), dtype=torch.bfloat16, device=dev)
    kw = torch.randn((256,), dtype=torch.bfloat16, device=dev)
    cos_sin = torch.randn((T, 192), dtype=torch.bfloat16, device=dev) * 0.5
    pat = (torch.arange(64, dtype=torch.int32, device=dev) * 2)  # B10 compact [64]
    q_out = torch.empty((T, nq * 256), dtype=torch.bfloat16, device=dev)
    k_out = torch.empty((T, nkv * 256), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((T, nkv * 256), dtype=torch.bfloat16, device=dev)
    g_out = torch.empty((T, nq * 256), dtype=torch.bfloat16, device=dev)
    eps = 1e-6

    runner.call("aclnnXllmSplitQkvRmsnormMrope", [
        ("t", qkvg), ("t", qw), ("t", kw), ("t", cos_sin), ("t", pat),
        ("f64", eps), ("i64", nq), ("i64", nkv),
        ("t", q_out), ("t", k_out), ("t", v_out), ("t", g_out),
    ])
    torch.npu.synchronize()

    q_el, kv_el = nq * 256, nkv * 256
    assert torch.equal(g_out.cpu(), qkvg[:, q_el:2 * q_el].cpu())
    assert torch.equal(v_out.cpu(), qkvg[:, 2 * q_el + kv_el:].cpu())

    def ref_head_norm_rope(x_bf, w_bf, nh):
        xf = x_bf.float().view(T, nh, 256)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xf = xf * rms * w_bf.float().view(1, 1, 256)
        cs = cos_sin[:, :64].float()
        c, s = cs[:, :32].unsqueeze(1), cs[:, 32:64].unsqueeze(1)
        x0, x1 = xf[:, :, :32].clone(), xf[:, :, 32:64].clone()
        xf[:, :, :32] = x0 * c - x1 * s
        xf[:, :, 32:64] = x1 * c + x0 * s
        return xf.view(T, nh * 256)

    assert_close_bf16(q_out, ref_head_norm_rope(qkvg[:, :q_el], qw, nq), "SplitQkvRmsnormMrope.q_out")
    assert_close_bf16(k_out, ref_head_norm_rope(qkvg[:, 2 * q_el:2 * q_el + kv_el], kw, nkv), "SplitQkvRmsnormMrope.k_out")

    runner.call("aclnnXllmSplitQkvRmsnormMrope", [
        ("t", qkvg), ("t", qw), ("t", kw), ("t", cos_sin), ("t", torch.zeros((32,), dtype=torch.int32, device=dev)),
        ("f64", eps), ("i64", nq), ("i64", nkv),
        ("t", q_out), ("t", k_out), ("t", v_out), ("t", g_out),
    ], expect_fail=True)
    runner.call("aclnnXllmSplitQkvRmsnormMrope", [
        ("t", qkvg), ("t", qw), ("t", kw), ("t", cos_sin), ("t", pat),
        ("f64", eps), ("i64", 17), ("i64", nkv),
        ("t", q_out), ("t", k_out), ("t", v_out), ("t", g_out),
    ], expect_fail=True)
    print("  [PASS] SplitQkvRmsnormMrope B10/B15 checks")


def check_cascade_flash_decode(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnCascadeFlashDecode ...")
    nblk = 16
    k_cache = torch.randn((nblk, 128, 1, 256), dtype=torch.bfloat16, device=dev) * 0.25
    v_cache = torch.randn((nblk, 128, 1, 256), dtype=torch.bfloat16, device=dev) * 0.25
    # Put distinctive large values in physical page 0 to prove B03 never leaks page 0 on invalid -1!
    v_cache[0].fill_(99.0)
    scale = 1.0 / math.sqrt(256.0)

    # B04 CRITICAL regression: rows share first & last block [4, 7, 9] vs [4, 8, 9] but diverge in middle!
    B = 2
    q = torch.randn((B, 8, 256), dtype=torch.bfloat16, device=dev) * 0.5
    bt = torch.tensor([[4, 7, 9, 0], [4, 8, 9, 0]], dtype=torch.int32, device=dev)
    sls = torch.tensor([384, 384], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", q), ("t", k_cache), ("t", v_cache), ("t", bt), ("t", sls), ("t", None),
        ("f64", scale), ("i64", 0), ("i64", 1), ("t", out),
    ])
    torch.npu.synchronize()

    ref = torch.zeros((B, 8, 256), dtype=torch.float32)
    kc, vc, qc = k_cache.float().cpu(), v_cache.float().cpu(), q.float().cpu()
    btc = bt.cpu()
    for b in range(B):
        ks = torch.cat([kc[int(btc[b, i]), :, 0, :] for i in range(3)], dim=0)
        vs = torch.cat([vc[int(btc[b, i]), :, 0, :] for i in range(3)], dim=0)
        scores = (qc[b] @ ks.T) * scale
        probs = torch.softmax(scores, dim=-1)
        ref[b] = probs @ vs
    assert_close_bf16(out, ref, "CascadeFlashDecode(B04 middle-block [4,7,9] vs [4,8,9])", atol=3e-2, rtol=3e-2)

    # B04 CRITICAL regression #2: 3-row counterexample [4,7], [4,8], [9,7] -> row 1 mismatches at k=1,
    # row 2 mismatches at k=0 -> commonBlks MUST be 0 (NOT 1)!
    q3 = torch.randn((3, 8, 256), dtype=torch.bfloat16, device=dev) * 0.5
    bt3 = torch.tensor([[4, 7, 0, 0], [4, 8, 0, 0], [9, 7, 0, 0]], dtype=torch.int32, device=dev)
    sls3 = torch.tensor([256, 256, 256], dtype=torch.int32, device=dev)
    out3 = torch.empty_like(q3)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", q3), ("t", k_cache), ("t", v_cache), ("t", bt3), ("t", sls3), ("t", None),
        ("f64", scale), ("i64", 0), ("i64", 1), ("t", out3),
    ])
    torch.npu.synchronize()
    ref3 = torch.zeros((3, 8, 256), dtype=torch.float32)
    q3c, bt3c = q3.float().cpu(), bt3.cpu()
    for b in range(3):
        ks = torch.cat([kc[int(bt3c[b, i]), :, 0, :] for i in range(2)], dim=0)
        vs = torch.cat([vc[int(bt3c[b, i]), :, 0, :] for i in range(2)], dim=0)
        ref3[b] = torch.softmax((q3c[b] @ ks.T) * scale, dim=-1) @ vs
    assert_close_bf16(out3, ref3, "CascadeFlashDecode(B04 3-row [4,7]/[4,8]/[9,7])", atol=3e-2, rtol=3e-2)

    # B03 regression: invalid block ID -1 at page 0 must clamp seq_len to 0 (output == 0, NEVER leak page 0's 99.0!)
    bt_bad = torch.tensor([[-1, 4, 7, 9]], dtype=torch.int32, device=dev)
    sls_bad = torch.tensor([256], dtype=torch.int32, device=dev)
    out_bad = torch.empty((1, 8, 256), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", q[:1]), ("t", k_cache), ("t", v_cache), ("t", bt_bad), ("t", sls_bad), ("t", None),
        ("f64", scale), ("i64", 0), ("i64", 1), ("t", out_bad),
    ])
    torch.npu.synchronize()
    assert out_bad.float().abs().max().item() == 0.0, "B03 FAILED: invalid block -1 leaked foreign KV page 0!"
    print("  [PASS] CascadeFlashDecode B03 invalid block -1 clamped without leaking page 0")

    # B02/B03 negative contracts
    bad_q = torch.randn((1, 4, 256), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", bad_q), ("t", k_cache), ("t", v_cache), ("t", bt[:1]), ("t", sls[:1]), ("t", None),
        ("f64", scale), ("i64", 0), ("i64", 1), ("t", torch.empty_like(bad_q)),
    ], expect_fail=True)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", q), ("t", k_cache), ("t", v_cache), ("t", bt), ("t", sls), ("t", None),
        ("f64", scale), ("i64", -1), ("i64", 1), ("t", out),
    ], expect_fail=True)
    runner.call("aclnnCascadeFlashDecode", [
        ("t", q), ("t", k_cache), ("t", v_cache), ("t", bt), ("t", sls), ("t", None),
        ("f64", scale), ("i64", 10), ("i64", 1), ("t", out),
    ], expect_fail=True)
    print("  [PASS] CascadeFlashDecode B02/B03 negative contracts")


def check_fused_moe_decode(runner: AclnnRunner, dev: torch.device):
    print("Checking aclnnXllmFusedMoeDecode (EP2 Key2 NZ_NT / Key3 ND_NT / Key4 NZ_NN + contracts) ...")
    torch.npu.empty_cache()
    torch.manual_seed(123)
    # Build BF16 weights on CPU first to avoid a temporary 1 GiB FP32 NPU buffer on busy cards;
    # scale weights so output magnitude (~1.0) is well above atol and all-zero output cannot pass.
    w13_nk_cpu = (torch.randn((128, 1024, 2048), dtype=torch.float32) * 0.08).to(torch.bfloat16).contiguous()
    w2_nk_cpu = (torch.randn((128, 2048, 512), dtype=torch.float32) * 0.08).to(torch.bfloat16).contiguous()
    w13_kn_cpu = w13_nk_cpu.transpose(1, 2).contiguous()  # [128, 2048, 1024]
    w2_kn_cpu = w2_nk_cpu.transpose(1, 2).contiguous()    # [128, 512, 2048]
    w13_f = w13_nk_cpu.float()
    w2_f = w2_nk_cpu.float()

    def _moe_ref(h_f, ids_c, w_f, ep_start, ep_end, sh_f=None, gw_f=None):
        T_loc = h_f.shape[0]
        ref = torch.zeros((T_loc, 2048), dtype=torch.float32)
        for t in range(T_loc):
            for k in range(8):
                e = int(ids_c[t, k].item())
                if ep_start <= e < ep_end:
                    le = e - ep_start
                    gu = h_f[t] @ w13_f[le].T
                    act = torch.nn.functional.silu(gu[:512]) * gu[512:]
                    ref[t] += (act @ w2_f[le].T) * w_f[t, k].item()
            if sh_f is not None:
                if gw_f is not None:
                    g = torch.sigmoid((h_f[t] * gw_f[0]).sum())
                    ref[t] += sh_f[t] * g
                else:
                    ref[t] += sh_f[t]
        return ref

    # 1. Key 3 (EP2 ND_NT): odd T=3 (B07 DataCopyPad 48B)
    T = 3
    hidden = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev) * 0.5
    topk_ids = torch.randint(0, 128, (T, 8), dtype=torch.int32, device=dev)
    topk_w = torch.softmax(torch.randn((T, 8), dtype=torch.float32, device=dev), dim=-1).to(torch.bfloat16)
    w13_nd = w13_nk_cpu.to(dev)
    w2_nd = w2_nk_cpu.to(dev)
    out = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmFusedMoeDecode", [
        ("t", hidden), ("t", topk_ids), ("t", topk_w), ("t", w13_nd), ("t", w2_nd),
        ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out),
    ])
    torch.npu.synchronize()
    ref3 = _moe_ref(hidden.float().cpu(), topk_ids.cpu(), topk_w.float().cpu(), 0, 128)
    assert ref3.abs().max().item() > 0.2, f"FusedMoE reference magnitude too small: {ref3.abs().max().item()}"
    assert_close_bf16(out, ref3, "FusedMoeDecode(Key3 EP2 ND_NT T=3)", atol=5e-2, rtol=5e-2)

    # 2. Key 2 (EP2 FRACTAL_NZ_NT): T=3 against identical golden
    w13_nz_nt = torch_npu.npu_format_cast(w13_nd, ACL_FORMAT_FRACTAL_NZ)
    w2_nz_nt = torch_npu.npu_format_cast(w2_nd, ACL_FORMAT_FRACTAL_NZ)
    w13_nz_nt_raw = runner.make_nz_tensor(w13_nz_nt)
    w2_nz_nt_raw = runner.make_nz_tensor(w2_nz_nt)
    out_k2 = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    try:
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_nz_nt_raw), ("raw", w2_nz_nt_raw),
            ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out_k2),
        ])
        torch.npu.synchronize()
        assert_close_bf16(out_k2, ref3, "FusedMoeDecode(Key2 EP2 NZ_NT T=3)", atol=5e-2, rtol=5e-2)
    finally:
        runner.destroy_tensors([w13_nz_nt_raw, w2_nz_nt_raw])
    del w13_nd, w2_nd, w13_nz_nt, w2_nz_nt
    torch.npu.empty_cache()

    # 3. Key 4 (EP2 FRACTAL_NZ_NN): covers BOTH regimes (T=1/3 nMTiles<12 AND T=16/64 nMTiles>=12 N256),
    #    5D & 4D NZ storage descriptors, rank-1 slice ep=[128,256) with remote experts, and shared_out+shared_gate_w!
    w13_kn_dev = w13_kn_cpu.to(dev)
    w2_kn_dev = w2_kn_cpu.to(dev)
    w13_nz_nn = torch_npu.npu_format_cast(w13_kn_dev, ACL_FORMAT_FRACTAL_NZ)
    w2_nz_nn = torch_npu.npu_format_cast(w2_kn_dev, ACL_FORMAT_FRACTAL_NZ)
    del w13_kn_dev, w2_kn_dev
    w13_k4_5d = runner.make_nz_tensor(w13_nz_nn, use_4d_storage=False)
    w2_k4_5d = runner.make_nz_tensor(w2_nz_nn, use_4d_storage=False)
    w13_k4_4d = runner.make_nz_tensor(w13_nz_nn, use_4d_storage=True)
    w2_k4_4d = runner.make_nz_tensor(w2_nz_nn, use_4d_storage=True)
    try:
        # 3a. T=3 (small-batch RunStage1AicEp2 / RunStage2AicEp2, 5D NZ) against exact same ref3
        out_k4 = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_k4_5d), ("raw", w2_k4_5d),
            ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out_k4),
        ])
        torch.npu.synchronize()
        assert_close_bf16(out_k4, ref3, "FusedMoeDecode(Key4 EP2 NZ_NN T=3 5D)", atol=5e-2, rtol=5e-2)

        # 3b. T=1 (single-token reuse path, 4D NZ storage)
        h1 = hidden[:1].contiguous()
        ids1 = torch.tensor([[0, 7, 15, 31, 64, 95, 111, 127]], dtype=torch.int32, device=dev)
        w1 = topk_w[:1].contiguous()
        out1 = torch.empty((1, 2048), dtype=torch.bfloat16, device=dev)
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", h1), ("t", ids1), ("t", w1), ("raw", w13_k4_4d), ("raw", w2_k4_4d),
            ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out1),
        ])
        torch.npu.synchronize()
        ref1 = _moe_ref(h1.float().cpu(), ids1.cpu(), w1.float().cpu(), 0, 128)
        assert_close_bf16(out1, ref1, "FusedMoeDecode(Key4 EP2 NZ_NN T=1 4D)", atol=5e-2, rtol=5e-2)

        # 3c. T=16 (C16 Non-MTP, hits N256 8KB-burst path! + ep=[128,256) with remote experts + shared_gate)
        for T_big in (16, 64):
            torch.manual_seed(400 + T_big)
            hb = torch.randn((T_big, 2048), dtype=torch.bfloat16, device=dev) * 0.5
            # Mix local [128..255] and remote [0..127] experts across tokens
            idsb = torch.randint(0, 256, (T_big, 8), dtype=torch.int32, device=dev)
            wb = torch.softmax(torch.randn((T_big, 8), dtype=torch.float32, device=dev), dim=-1).to(torch.bfloat16)
            shb = torch.randn((T_big, 2048), dtype=torch.bfloat16, device=dev) * 0.25
            gwb = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev) * 0.1
            outb = torch.empty((T_big, 2048), dtype=torch.bfloat16, device=dev)
            runner.call("aclnnXllmFusedMoeDecode", [
                ("t", hb), ("t", idsb), ("t", wb), ("raw", w13_k4_5d), ("raw", w2_k4_5d),
                ("t", shb), ("t", gwb), ("i64", 128), ("i64", 256), ("t", outb),
            ])
            torch.npu.synchronize()
            refb = _moe_ref(hb.float().cpu(), idsb.cpu(), wb.float().cpu(), 128, 256, shb.float().cpu(), gwb.float().cpu())
            assert_close_bf16(outb, refb, f"FusedMoeDecode(Key4 EP2 NZ_NN T={T_big} N256+SharedGate)", atol=6e-2, rtol=5e-2)

        # 4. Negative contracts (B01/B06/B13 + Key4 layout/packing guards)
        # B01: 128 experts with epEnd=256 (epEnd-epStart=256 != 128) MUST fail
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_k4_5d), ("raw", w2_k4_5d),
            ("t", None), ("t", None), ("i64", 0), ("i64", 256), ("t", out_k4),
        ], expect_fail=True)
        # B13: shared_gate_w without shared_out MUST fail
        gw = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_k4_5d), ("raw", w2_k4_5d),
            ("t", None), ("t", gw), ("i64", 0), ("i64", 128), ("t", out_k4),
        ], expect_fail=True)
        # Key4 negative: invalid FRACTAL_NZ shape [128, 1024, 1024] MUST fail
        w13_bad_nz = runner.make_raw_tensor(
            [128, 1024, 1024], ACL_BF16, w13_nz_nn.data_ptr(),
            acl_format=ACL_FORMAT_FRACTAL_NZ, storage_shape=[128, 64, 64, 16, 16],
        )
        # Key4 negative: ND format with NN shape [128, 2048, 1024] MUST fail
        w13_nd_nn = runner.make_raw_tensor([128, 2048, 1024], ACL_BF16, w13_nz_nn.data_ptr(), acl_format=ACL_FORMAT_ND)
        w2_nd_nn = runner.make_raw_tensor([128, 512, 2048], ACL_BF16, w2_nz_nn.data_ptr(), acl_format=ACL_FORMAT_ND)
        # Key4 negative: mixed w13(NZ_NN) + w2(NZ_NT) MUST fail
        w2_mix_nt = runner.make_raw_tensor(
            [128, 2048, 512], ACL_BF16, w2_nz_nn.data_ptr(),
            acl_format=ACL_FORMAT_FRACTAL_NZ, storage_shape=[128, 32, 128, 16, 16],
        )
        try:
            runner.call("aclnnXllmFusedMoeDecode", [
                ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_bad_nz), ("raw", w2_k4_5d),
                ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out_k4),
            ], expect_fail=True)
            runner.call("aclnnXllmFusedMoeDecode", [
                ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_nd_nn), ("raw", w2_nd_nn),
                ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out_k4),
            ], expect_fail=True)
            runner.call("aclnnXllmFusedMoeDecode", [
                ("t", hidden), ("t", topk_ids), ("t", topk_w), ("raw", w13_k4_5d), ("raw", w2_mix_nt),
                ("t", None), ("t", None), ("i64", 0), ("i64", 128), ("t", out_k4),
            ], expect_fail=True)
        finally:
            runner.destroy_tensors([w13_bad_nz, w13_nd_nn, w2_nd_nn, w2_mix_nt])
    finally:
        runner.destroy_tensors([w13_k4_5d, w2_k4_5d, w13_k4_4d, w2_k4_4d])
    del w13_nz_nn, w2_nz_nn
    torch.npu.empty_cache()

    # 5. Key 1 (EP1 FRACTAL_NZ_NN, 256 experts) non-regression verification
    torch.manual_seed(777)
    T1 = 4
    h_ep1 = torch.randn((T1, 2048), dtype=torch.bfloat16, device=dev) * 0.5
    ids_ep1 = torch.randint(0, 256, (T1, 8), dtype=torch.int32, device=dev)
    w_ep1 = torch.softmax(torch.randn((T1, 8), dtype=torch.float32, device=dev), dim=-1).to(torch.bfloat16)
    w13_ep1_cpu = (torch.randn((256, 2048, 512), dtype=torch.float32) * 0.08).to(torch.bfloat16).contiguous()
    w2_ep1_cpu = (torch.randn((256, 256, 2048), dtype=torch.float32) * 0.08).to(torch.bfloat16).contiguous()
    w13_ep1_nz = torch_npu.npu_format_cast(w13_ep1_cpu.to(dev), ACL_FORMAT_FRACTAL_NZ)
    w2_ep1_nz = torch_npu.npu_format_cast(w2_ep1_cpu.to(dev), ACL_FORMAT_FRACTAL_NZ)
    w13_k1_raw = runner.make_nz_tensor(w13_ep1_nz)
    w2_k1_raw = runner.make_nz_tensor(w2_ep1_nz)
    out_ep1 = torch.empty((T1, 2048), dtype=torch.bfloat16, device=dev)
    try:
        runner.call("aclnnXllmFusedMoeDecode", [
            ("t", h_ep1), ("t", ids_ep1), ("t", w_ep1), ("raw", w13_k1_raw), ("raw", w2_k1_raw),
            ("t", None), ("t", None), ("i64", 0), ("i64", 256), ("t", out_ep1),
        ])
        torch.npu.synchronize()
    finally:
        runner.destroy_tensors([w13_k1_raw, w2_k1_raw])
    hf, idsc, wf = h_ep1.float().cpu(), ids_ep1.cpu(), w_ep1.float().cpu()
    ref_ep1 = torch.zeros((T1, 2048), dtype=torch.float32)
    for ti in range(T1):
        for ki in range(8):
            e = int(idsc[ti, ki].item())
            gu = hf[ti] @ w13_ep1_cpu[e].float()
            act = torch.nn.functional.silu(gu[:256]) * gu[256:]
            ref_ep1[ti] += (act @ w2_ep1_cpu[e].float()) * wf[ti, ki].item()
    assert_close_bf16(out_ep1, ref_ep1, "FusedMoeDecode(Key1 EP1 NZ_NN T=4)", atol=5e-2, rtol=5e-2)
    print("  [PASS] FusedMoeDecode Key1(EP1 NZ_NN)/Key2(EP2 NZ_NT)/Key3(EP2 ND_NT)/Key4(EP2 NZ_NN) + all negative contracts!")


def check_p2p_host_contracts(runner: AclnnRunner, dev: torch.device):
    print("Checking P2P Host Contracts (A02/A08/A09) ...")
    bad_x = torch.randn((2, 1024), dtype=torch.bfloat16, device=dev)
    bad_res = torch.randn((2, 1024), dtype=torch.bfloat16, device=dev)
    gamma = torch.randn((2048,), dtype=torch.bfloat16, device=dev)
    ipc_ok = torch.zeros((AR_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=dev)
    gen_ok = torch.zeros((512,), dtype=torch.int64, device=dev)
    runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", bad_x), ("t", bad_res), ("t", gamma), ("t", ipc_ok), ("t", ipc_ok), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty_like(bad_x)), ("t", torch.empty_like(bad_x)),
    ], expect_fail=True)

    ok_x = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    ok_res = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    short_ipc = torch.zeros((1024,), dtype=torch.uint8, device=dev)
    runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", ok_x), ("t", ok_res), ("t", gamma), ("t", short_ipc), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty_like(ok_x)), ("t", torch.empty_like(ok_x)),
    ], expect_fail=True)

    ag_x = torch.randn((4, 256), dtype=torch.bfloat16, device=dev)
    ag_ipc_ok = torch.zeros((AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=dev)
    ag_gen_ok = torch.zeros((1024,), dtype=torch.int64, device=dev)
    ag_out = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc_ok), ("t", None), ("t", ag_gen_ok), ("i64", -(1 << 63)), ("t", ag_out),
    ], expect_fail=True)
    bad_ag_x = torch.randn((4, 24), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmP2pAllgatherDim1", [
        ("t", bad_ag_x), ("t", ag_ipc_ok), ("t", ag_ipc_ok), ("t", ag_gen_ok), ("i64", 0),
        ("t", torch.empty((4, 48), dtype=torch.bfloat16, device=dev)),
    ], expect_fail=True)
    runner.call("aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", short_ipc), ("t", ag_ipc_ok), ("t", ag_gen_ok), ("i64", 0), ("t", ag_out),
    ], expect_fail=True)
    print("  [PASS] P2P Host contracts (A02/A08/A09)")


# ==============================================================================
# Direct-IPC Key 1 TP2 Verification (peer_ipc != None on 2 NPUs in 1 process)
# ==============================================================================

def run_direct_ipc_tp2(devices: List[int], opapi_path: str):
    assert len(devices) == 2, f"Direct-IPC Key 1 requires exactly 2 devices, got {devices}"
    d0, d1 = devices[0], devices[1]
    print(f"Checking Direct-IPC Key 1 TP2 on devices {d0}, {d1} ...")

    runner = AclnnRunner(opapi_path)
    torch.npu.set_device(d0)
    rc0 = runner.libacl.aclrtDeviceEnablePeerAccess(d1, 0)
    torch.npu.set_device(d1)
    rc1 = runner.libacl.aclrtDeviceEnablePeerAccess(d0, 0)
    assert rc0 == 0 and rc1 == 0, f"aclrtDeviceEnablePeerAccess({d0}<->{d1}) failed: rc=({rc0}, {rc1})"
    print(f"  aclrtDeviceEnablePeerAccess({d0}<->{d1}): rc=({rc0}, {rc1})")

    dev0, dev1 = torch.device(f"npu:{d0}"), torch.device(f"npu:{d1}")
    ar_ipc = [torch.zeros((AR_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in (dev0, dev1)]
    ag_ipc = [torch.zeros((AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in (dev0, dev1)]
    ar_gen = [torch.zeros((512,), dtype=torch.int64, device=d) for d in (dev0, dev1)]
    ag_gen = [torch.zeros((1024,), dtype=torch.int64, device=d) for d in (dev0, dev1)]
    streams = [torch.npu.Stream(device=dev0), torch.npu.Stream(device=dev1)]
    torch.npu.synchronize(dev0)
    torch.npu.synchronize(dev1)

    def launch_both(fn_per_rank):
        errs = []
        def _w(r):
            try:
                torch.npu.set_device(devices[r])
                fn_per_rank(r)
                streams[r].synchronize()
            except BaseException as exc:
                errs.append((r, exc))
        ts = [threading.Thread(target=_w, args=(r,)) for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0][1]

    # 1. Direct-IPC AllReduceAddRmsNorm Key 1 accuracy + A07 cancellation symmetry
    for T in (1, 16):
        torch.manual_seed(700 + T)
        xs = [torch.randn((T, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(2)]
        res_c = torch.randn((T, 2048), dtype=torch.bfloat16) * 0.25
        gam_c = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
        xd = [xs[r].to(dev) for r, dev in enumerate((dev0, dev1))]
        rd = [res_c.to(dev) for dev in (dev0, dev1)]
        gd = [gam_c.to(dev) for dev in (dev0, dev1)]
        yd = [torch.empty_like(xd[r]) for r in range(2)]
        rod = [torch.empty_like(xd[r]) for r in range(2)]
        torch.npu.synchronize(dev0)
        torch.npu.synchronize(dev1)

        def _ar_step(r):
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", xd[r]), ("t", rd[r]), ("t", gd[r]),
                ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
                ("f64", 1e-6), ("t", yd[r]), ("t", rod[r]),
            ], stream_ptr=streams[r].npu_stream)
        launch_both(_ar_step)

        sum_ref = xs[0].float() + xs[1].float() + res_c.float()
        y_ref = sum_ref * torch.rsqrt(sum_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (gam_c.float() + 1.0)
        for r in range(2):
            assert (ar_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
            assert_close_bf16(rod[r], sum_ref, f"DirectIPC_Key1_AR(r={r},T={T}).res_out")
            assert_close_bf16(yd[r], y_ref, f"DirectIPC_Key1_AR(r={r},T={T}).y_out")
        assert torch.equal(rod[0].cpu(), rod[1].cpu()), "DirectIPC Key1 residual_out differs across ranks!"

    # A07 cancellation on Direct-IPC Key 1
    xd_adv = [
        torch.full((4, 2048), float(1 << 24), dtype=torch.bfloat16, device=dev0),
        torch.full((4, 2048), -float(1 << 24), dtype=torch.bfloat16, device=dev1),
    ]
    rd_adv = [torch.ones((4, 2048), dtype=torch.bfloat16, device=d) for d in (dev0, dev1)]
    gd_adv = [torch.zeros((2048,), dtype=torch.bfloat16, device=d) for d in (dev0, dev1)]
    yd_adv = [torch.empty_like(xd_adv[r]) for r in range(2)]
    rod_adv = [torch.empty_like(xd_adv[r]) for r in range(2)]
    # Synchronize default-stream tensor fills before consuming on dedicated streams
    torch.npu.synchronize(dev0)
    torch.npu.synchronize(dev1)
    launch_both(lambda r: runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", xd_adv[r]), ("t", rd_adv[r]), ("t", gd_adv[r]),
        ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
        ("f64", 1e-6), ("t", yd_adv[r]), ("t", rod_adv[r]),
    ], stream_ptr=streams[r].npu_stream))
    for r in range(2):
        assert torch.all(rod_adv[r].float().cpu() == 1.0), f"DirectIPC A07 FAILED on rank {r}!"
    print("  [PASS] Direct-IPC Key 1 A07 bit-exact cancellation symmetry")

    # 2. Direct-IPC AllGatherDim1 Key 1 accuracy + A05b sandwich
    for T, C in ((32, 512), (1, 16), (32, 512)):
        torch.manual_seed(900 + T)
        xs = [torch.randn((T, C), dtype=torch.bfloat16) for _ in range(2)]
        xd = [xs[r].to(dev) for r, dev in enumerate((dev0, dev1))]
        od = [torch.empty((T, 2 * C), dtype=torch.bfloat16, device=dev) for dev in (dev0, dev1)]
        torch.npu.synchronize(dev0)
        torch.npu.synchronize(dev1)
        launch_both(lambda r: runner.call("aclnnXllmP2pAllgatherDim1", [
            ("t", xd[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
            ("i64", r), ("t", od[r]),
        ], stream_ptr=streams[r].npu_stream))
        ref = torch.cat(xs, dim=1)
        for r in range(2):
            assert torch.equal(od[r].cpu(), ref), f"DirectIPC AG mismatch on rank {r} (T={T},C={C})"
            assert (ag_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
    print("  [PASS] Direct-IPC Key 1 AllGatherDim1 accuracy + A05b sandwich")


# ==============================================================================
# ACLSHMEM Key 2 Multi-NPU Distributed Tests (TP2 / TP4 / TP8)
# Exact 184-byte ABI matching third_party/shmem/include/host/shmem_host_def.h
# ==============================================================================

class AclshmemInitOptionalAttr(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int32),
        ("data_op_engine_type", ctypes.c_int32),
        ("shm_init_timeout", ctypes.c_uint32),
        ("shm_create_timeout", ctypes.c_uint32),
        ("control_operation_timeout", ctypes.c_uint32),
        ("sockFd", ctypes.c_int32),
    ]


class AclshmemRuntimeConfig(ctypes.Structure):
    _fields_ = [
        ("udma_shared_jetty", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 15),
    ]


class AclshmemxInitAttr(ctypes.Structure):
    _fields_ = [
        ("my_pe", ctypes.c_int32),
        ("n_pes", ctypes.c_int32),
        ("ip_port", ctypes.c_char * ACLSHMEM_MAX_IP_PORT_LEN),
        ("local_mem_size", ctypes.c_uint64),
        ("option_attr", AclshmemInitOptionalAttr),
        ("comm_args", ctypes.c_void_p),
        ("instance_id", ctypes.c_uint64),
        ("runtime_config", AclshmemRuntimeConfig),
    ]


assert ctypes.sizeof(AclshmemxInitAttr) == 184, f"Unexpected aclshmemx_init_attr_t size: {ctypes.sizeof(AclshmemxInitAttr)}"


def _multi_worker(rank: int, devices: List[int], ip_port: str, opapi_path: str, shmem_path: str):
    world_size = len(devices)
    dev_id = devices[rank]
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    runner = AclnnRunner(opapi_path)

    libshmem = ctypes.CDLL(shmem_path, mode=ctypes.RTLD_GLOBAL)
    libshmem.aclshmemx_set_conf_store_tls.argtypes = [ctypes.c_bool, ctypes.c_char_p, ctypes.c_uint32]
    libshmem.aclshmemx_set_conf_store_tls.restype = ctypes.c_int32
    libshmem.aclshmemx_init_attr.argtypes = [ctypes.c_uint32, ctypes.POINTER(AclshmemxInitAttr)]
    libshmem.aclshmemx_init_attr.restype = ctypes.c_int
    libshmem.aclshmem_malloc.argtypes = [ctypes.c_size_t]
    libshmem.aclshmem_malloc.restype = ctypes.c_void_p
    libshmem.aclshmem_free.argtypes = [ctypes.c_void_p]
    libshmem.aclshmem_free.restype = ctypes.c_int
    libshmem.aclshmem_barrier_all.argtypes = []
    libshmem.aclshmem_barrier_all.restype = None
    libshmem.aclshmem_finalize.argtypes = []
    libshmem.aclshmem_finalize.restype = ctypes.c_int

    libshmem.aclshmemx_set_conf_store_tls(False, None, 0)
    n_peers = world_size - 1
    heap_mb = max(96, n_peers * 40)
    attr = AclshmemxInitAttr()
    attr.my_pe = rank
    attr.n_pes = world_size
    attr.ip_port = ip_port.encode("utf-8")
    attr.local_mem_size = heap_mb * 1024 * 1024
    attr.option_attr.version = (2 << 16) + ctypes.sizeof(AclshmemxInitAttr)
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE
    attr.option_attr.shm_init_timeout = ACLSHMEM_DEFAULT_TIMEOUT
    attr.option_attr.shm_create_timeout = ACLSHMEM_DEFAULT_TIMEOUT
    attr.option_attr.control_operation_timeout = ACLSHMEM_DEFAULT_TIMEOUT
    attr.option_attr.sockFd = 0
    attr.comm_args = None
    attr.instance_id = 0

    rc = libshmem.aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, ctypes.byref(attr))
    assert rc == 0, f"[rank {rank}] aclshmemx_init_attr failed: {rc}"

    ar_bytes = n_peers * AR_PEER_STRIDE_BYTES
    ag_bytes = n_peers * AG_PEER_STRIDE_BYTES
    ar_ptr = libshmem.aclshmem_malloc(ar_bytes)
    ag_ptr = libshmem.aclshmem_malloc(ag_bytes)
    assert ar_ptr and ag_ptr, f"[rank {rank}] aclshmem_malloc failed"

    runner.libacl.aclrtMemset(ctypes.c_void_p(ar_ptr), ar_bytes, 0, ar_bytes)
    runner.libacl.aclrtMemset(ctypes.c_void_p(ag_ptr), ag_bytes, 0, ag_bytes)
    libshmem.aclshmem_barrier_all()

    ar_ipc_t = runner.make_raw_tensor([ar_bytes], ACL_UINT8, ar_ptr)
    ag_ipc_t = runner.make_raw_tensor([ag_bytes], ACL_UINT8, ag_ptr)
    ar_gen = torch.zeros((512,), dtype=torch.int64, device=dev)
    ag_gen = torch.zeros((1024,), dtype=torch.int64, device=dev)

    try:
        # 1. AllReduceAddRmsNorm Key 2 accuracy + A06 multi-peer loop stress
        for T in (1, 16, 64):
            torch.manual_seed(100 + T)
            all_x = [torch.randn((T, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(world_size)]
            res_cpu = torch.randn((T, 2048), dtype=torch.bfloat16) * 0.25
            gamma_cpu = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
            x_d = all_x[rank].to(dev)
            res_d = res_cpu.to(dev)
            gamma_d = gamma_cpu.to(dev)
            y_d = torch.empty_like(x_d)
            ro_d = torch.empty_like(x_d)
            eps = 1e-6

            iters = 10 if T == 16 else 2
            for _ in range(iters):
                runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                    ("t", x_d), ("t", res_d), ("t", gamma_d),
                    ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                    ("f64", eps), ("t", y_d), ("t", ro_d),
                ])
            torch.npu.synchronize()

            err_slots = ar_gen.cpu().view(-1, 8)[:, 1]
            assert (err_slots == 0).all(), f"[rank {rank}] non-zero sticky error slots: {err_slots.tolist()}"

            sum_x = all_x[0].float()
            for r in range(1, world_size):
                sum_x = sum_x + all_x[r].float()
            sum_ref = sum_x + res_cpu.float()
            y_ref = sum_ref * torch.rsqrt(sum_ref.pow(2).mean(dim=-1, keepdim=True) + eps) * (gamma_cpu.float() + 1.0)
            assert_close_bf16(ro_d, sum_ref, f"rank{rank} AR_TP{world_size}(T={T}).res_out")
            assert_close_bf16(y_d, y_ref, f"rank{rank} AR_TP{world_size}(T={T}).y_out")

        # 2. A07 Adversarial Cancellation Bit-Exact Rank-Symmetry Test
        T_adv = 4
        if rank == 0:
            x_adv = torch.full((T_adv, 2048), float(1 << 24), dtype=torch.bfloat16, device=dev)
        elif rank == 1:
            x_adv = torch.full((T_adv, 2048), -float(1 << 24), dtype=torch.bfloat16, device=dev)
        else:
            x_adv = torch.zeros((T_adv, 2048), dtype=torch.bfloat16, device=dev)
        res_adv = torch.ones((T_adv, 2048), dtype=torch.bfloat16, device=dev)
        gamma_adv = torch.zeros((2048,), dtype=torch.bfloat16, device=dev)
        y_adv = torch.empty_like(x_adv)
        ro_adv = torch.empty_like(x_adv)
        runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
            ("t", x_adv), ("t", res_adv), ("t", gamma_adv),
            ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
            ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
        ])
        torch.npu.synchronize()
        ro_vals = ro_adv.float().cpu()
        assert torch.all(ro_vals == 1.0), f"[rank {rank}] A07 FAILED! Expected 1.0, got [{ro_vals.min()}, {ro_vals.max()}]"
        if rank == 0:
            print(f"  [PASS] A07 bit-exact cancellation symmetry verified on TP{world_size} (all ranks == 1.0)")

        # 3. AllGatherDim1 Key 2 accuracy + A05b 2-slot ring sandwich
        for rnd in range(20):
            for (T, C) in ((32, 512), (1, 16), (32, 512)):
                torch.manual_seed(500 + rnd * 10 + T)
                all_x = [torch.randn((T, C), dtype=torch.bfloat16) for _ in range(world_size)]
                x_d = all_x[rank].to(dev)
                out_d = torch.empty((T, world_size * C), dtype=torch.bfloat16, device=dev)
                runner.call("aclnnXllmP2pAllgatherDim1", [
                    ("t", x_d), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen),
                    ("i64", -world_size), ("t", out_d),
                ])
                if rnd in (0, 19):
                    torch.npu.synchronize()
                    ref = torch.cat(all_x, dim=1)
                    assert torch.equal(out_d.cpu(), ref), f"[rank {rank}] AG_TP{world_size}(rnd={rnd},T={T},C={C}) mismatch!"
        torch.npu.synchronize()
        ag_err = ag_gen.cpu().view(-1, 8)[:, 1]
        assert (ag_err == 0).all(), f"[rank {rank}] AG non-zero error slots: {ag_err.tolist()}"
        if rank == 0:
            print(f"  [PASS] AllGatherDim1 TP{world_size} accuracy + A05b 20x large->tiny(myElems=0)->large sandwich")

        # 4. A01 P0 World-Size Mismatch Guard Test with true zero-copy sentinel tail check!
        if world_size >= 4:
            x_small = torch.ones((4, 256), dtype=torch.bfloat16, device=dev)
            # Allocate >= 4 * world_size * 256 bf16 (covers full TP4/TP8 write span!) filled with sentinel 7.0
            total_guard_elems = 4 * world_size * 256
            out_guarded = torch.full((total_guard_elems,), 7.0, dtype=torch.bfloat16, device=dev)
            out_raw_2 = runner.make_raw_tensor([4, 512], ACL_BF16, out_guarded.data_ptr())
            gen_chk = torch.zeros((1024,), dtype=torch.int64, device=dev)
            try:
                runner.call("aclnnXllmP2pAllgatherDim1", [
                    ("t", x_small), ("raw", ag_ipc_t), ("t", None), ("t", gen_chk),
                    ("i64", -2), ("raw", out_raw_2),
                ])
                torch.npu.synchronize()
            finally:
                runner.destroy_tensors([out_raw_2])
            err_code = int(gen_chk.cpu().view(-1, 8)[0, 1].item())
            assert err_code == 2, f"[rank {rank}] A01 FAILED: expected sticky error code 2, got {err_code}"
            tail = out_guarded[4 * 512:].float().cpu()
            assert torch.all(tail == 7.0), f"[rank {rank}] A01 FAILED: sentinel tail corrupted!"
            if rank == 0:
                print(f"  [PASS] A01 world-size mismatch trapped (err=2) with zero sentinel tail overwrite")

        libshmem.aclshmem_barrier_all()
    finally:
        runner.destroy_tensors([ar_ipc_t, ag_ipc_t])
        libshmem.aclshmem_free(ctypes.c_void_p(ar_ptr))
        libshmem.aclshmem_free(ctypes.c_void_p(ag_ptr))
        libshmem.aclshmem_finalize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "ipc", "multi"), default="single")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--devices", type=str, default="0,1")
    parser.add_argument("--port", type=int, default=29666)
    args = parser.parse_args()

    opapi_path = _find_opapi_so()
    print(f"Using libcust_opapi.so: {opapi_path}")

    if args.mode == "single":
        torch.npu.set_device(args.device)
        dev = torch.device(f"npu:{args.device}")
        runner = AclnnRunner(opapi_path)
        check_gamma_add_rms_norm(runner, dev)
        check_split_ba_and_qkvzba(runner, dev)
        check_moe_gating_and_swiglu(runner, dev)
        check_lse_merge(runner, dev)
        check_moe_combine_shared_gate(runner, dev)
        check_split_qkv_rmsnorm_mrope(runner, dev)
        check_cascade_flash_decode(runner, dev)
        check_fused_moe_decode(runner, dev)
        check_p2p_host_contracts(runner, dev)
        print("\nALL SINGLE-NPU CHECKS PASSED!")
    elif args.mode == "ipc":
        devices = [int(x) for x in args.devices.split(",") if x.strip()]
        run_direct_ipc_tp2(devices, opapi_path)
        print("\nALL DIRECT-IPC KEY 1 TP2 CHECKS PASSED!")
    else:
        shmem_path = _find_shmem_so()
        assert shmem_path, "Cannot locate libshmem.so for multi-NPU tests; set XLLM_SHMEM_SO"
        print(f"Using libshmem.so: {shmem_path}")
        devices = [int(x) for x in args.devices.split(",") if x.strip()]
        assert len(devices) in (2, 4, 8), f"Supported world sizes: 2, 4, 8 (got {devices})"
        ip_port = f"tcp://127.0.0.1:{args.port}"
        torch.multiprocessing.spawn(
            _multi_worker,
            args=(devices, ip_port, opapi_path, shmem_path),
            nprocs=len(devices),
            join=True,
        )
        print(f"\nALL MULTI-NPU ACLSHMEM TP{len(devices)} CHECKS PASSED!")


if __name__ == "__main__":
    main()
