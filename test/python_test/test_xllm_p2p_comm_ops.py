#!/usr/bin/env python3
"""Comprehensive L1-L4 verification & benchmark suite for CATCCOS + ACLSHMEM P2P ops.

Targets:
  - aclnnXllmP2pAllreduceAddRmsNorm (Key 1 Direct-IPC TP2 / Key 2 ACLSHMEM TP2, TP4, TP8)
  - aclnnXllmP2pAllgatherDim1       (Key 1 Direct-IPC TP2 / Key 2 ACLSHMEM TP2, TP4, TP8)

Coverage layers:
  - L1 (--mode host):  Exhaustive single-NPU Host InferShape/Tiling contract & negative tests
                       (dtypes, shapes, alignment, capacity, rank rules, buffer sizes).
  - L2 (--mode ipc / --mode multi):
      * Full shape matrix:
          - AR+Add+RMSNorm: T in {1, 7, 16, 48, 64}, 3D [2, 4, 2048], eps in {1e-6, 1e-5, 1e-2}
          - AllGatherDim1:  (1,16) myElems==0, (7,48)/(37,80) row-crossing non-pow2,
                            (32,512) single-tile, (1024,4096) multi-tile ping-pong,
                            (4096,2048) exact max slot capacity (8,388,608 bf16)
      * Cross-rank bit-exact equality verified via SHA-256 across ALL ranks (TP2 / TP4 / TP8)
      * A07 adversarial cancellation (adjacent & non-adjacent multi-rank cancellation)
      * 8-slot AR ring wrap-around (24x queued) & A05b 2-slot AG ring sandwich (20x queued)
      * Unsigned 64-bit generation wrap-around across INT64_MAX->INT64_MIN and -1->0->1
      * Device sticky error codes: kErrCommInit(1), kErrBufferTooSmall/WorldMismatch(2),
        sentinel tail zero-overwrite, and sticky preservation across subsequent valid calls
  - L3 (included in --mode ipc and --mode multi):
      * ACLGraph capture (aclmdlRICaptureBegin/End) + 100x aclmdlRIExecuteAsync replay
        with live in-place input updates & golden + cross-rank bit-exact checks
  - L4 (--mode bench):
      * Pure device kernel latency via aclrtEventElapsedTime:
          Key 1 Direct-IPC (TP2) vs Key 2 ACLSHMEM (TP2/TP4/TP8) vs HCCL decomposed baseline

Usage examples:
  python3 test_xllm_p2p_comm_ops.py --mode host  --device 0
  python3 test_xllm_p2p_comm_ops.py --mode ipc   --devices 0,1
  python3 test_xllm_p2p_comm_ops.py --mode multi --devices 0,1
  python3 test_xllm_p2p_comm_ops.py --mode multi --devices 0,1,2,3
  python3 test_xllm_p2p_comm_ops.py --mode multi --devices 0,1,2,3,4,5,6,7
  python3 test_xllm_p2p_comm_ops.py --mode bench --devices 0,1
  python3 test_xllm_p2p_comm_ops.py --mode bench --devices 0,1,2,3,4,5,6,7
"""

import argparse
import ctypes
import glob
import hashlib
import os
import statistics
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch_npu

# ACL data types & runtime enums
ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT32 = 3
ACL_UINT8 = 4
ACL_INT64 = 9
ACL_BF16 = 27
ACL_FORMAT_ND = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MODEL_RI_CAPTURE_MODE_RELAXED = 2

# CATCCOS + ACLSHMEM ring layout constants (must match op_kernel/*_tiling.h)
AR_DATA_BYTES_PER_PEER = 4194304    # 8 slots * 64 cores * 4096 bf16 * 2 B = 4 MiB
AR_FLAG_I64_PER_PEER = 4096         # 8 slots * 64 cores * 8 i64 = 32 KiB
AR_PEER_STRIDE_BYTES = 4227072      # 4 MiB + 32 KiB

AG_DATA_BYTES_PER_PEER = 33554432   # 2 slots * 8,388,608 bf16 * 2 B = 32 MiB
AG_FLAG_I64_PER_PEER = 1024         # 128 cores * 8 i64 = 8 KiB
AG_PEER_STRIDE_BYTES = 33562624     # 32 MiB + 8 KiB
AG_MAX_SLOT_ELEMS = 8388608

# ACLSHMEM public ABI constants (third_party/shmem/include/host/shmem_host_def.h)
ACLSHMEM_MAX_IP_PORT_LEN = 64
ACLSHMEMX_INIT_WITH_DEFAULT = 1
ACLSHMEM_DATA_OP_MTE = 1
ACLSHMEM_DEFAULT_TIMEOUT = 120


def _find_opapi_so() -> str:
    env_path = os.environ.get("XLLM_OPAPI_SO", "")
    if env_path and os.path.isfile(env_path):
        return env_path
    for root in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":"):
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


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def _assert_close_bf16(actual: torch.Tensor, ref_f32: torch.Tensor, name: str, atol: float = 2e-2, rtol: float = 2e-2):
    a = actual.float().cpu()
    r = ref_f32.float().cpu()
    assert a.shape == r.shape, f"{name}: shape mismatch {a.shape} vs {r.shape}"
    assert torch.isfinite(a).all(), f"{name}: non-finite values detected"
    diff = (a - r).abs()
    tol = atol + rtol * r.abs()
    bad = diff > tol
    if bad.any():
        max_abs = float(diff.max().item())
        rel = float((diff / (r.abs() + 1e-6)).max().item())
        raise AssertionError(f"{name}: FAILED (max_abs={max_abs:.6f}, max_rel={rel:.6f}, bad={int(bad.sum())}/{a.numel()})")


def _ar_rms_golden(xs_cpu: Sequence[torch.Tensor], res_cpu: torch.Tensor, gamma_cpu: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    # Strictly mirrors kernel rank-ordered FP32 reduction: (((x_0 + x_1) + ... + x_{N-1}) + res)
    acc = xs_cpu[0].float()
    for r in range(1, len(xs_cpu)):
        acc = acc + xs_cpu[r].float()
    sum_ref = acc + res_cpu.float()
    y_ref = sum_ref * torch.rsqrt(sum_ref.pow(2).mean(dim=-1, keepdim=True) + eps) * (gamma_cpu.float() + 1.0)
    return y_ref, sum_ref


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
        self.libacl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.libacl.aclrtMemcpy.restype = ctypes.c_int
        self.libacl.aclrtDeviceEnablePeerAccess.argtypes = [ctypes.c_int32, ctypes.c_uint32]
        self.libacl.aclrtDeviceEnablePeerAccess.restype = ctypes.c_int

        # ACLGraph (Model RI capture)
        self.libacl.aclmdlRICaptureBegin.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.libacl.aclmdlRICaptureBegin.restype = ctypes.c_int
        self.libacl.aclmdlRICaptureEnd.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.libacl.aclmdlRICaptureEnd.restype = ctypes.c_int
        self.libacl.aclmdlRIExecuteAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.libacl.aclmdlRIExecuteAsync.restype = ctypes.c_int
        self.libacl.aclmdlRIDestroy.argtypes = [ctypes.c_void_p]
        self.libacl.aclmdlRIDestroy.restype = ctypes.c_int

        # ACLRT Events for pure device kernel timing
        self.libacl.aclrtCreateEvent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.libacl.aclrtCreateEvent.restype = ctypes.c_int
        self.libacl.aclrtDestroyEvent.argtypes = [ctypes.c_void_p]
        self.libacl.aclrtDestroyEvent.restype = ctypes.c_int
        self.libacl.aclrtRecordEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.libacl.aclrtRecordEvent.restype = ctypes.c_int
        self.libacl.aclrtSynchronizeEvent.argtypes = [ctypes.c_void_p]
        self.libacl.aclrtSynchronizeEvent.restype = ctypes.c_int
        self.libacl.aclrtEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        self.libacl.aclrtEventElapsedTime.restype = ctypes.c_int

        self._ws_ptr = ctypes.c_void_p(0)
        self._ws_cap = 0

    @staticmethod
    def _dtype_to_acl(dtype: torch.dtype) -> int:
        return {
            torch.bfloat16: ACL_BF16,
            torch.float32: ACL_FLOAT,
            torch.float16: ACL_FLOAT16,
            torch.int32: ACL_INT32,
            torch.int64: ACL_INT64,
            torch.uint8: ACL_UINT8,
        }[dtype]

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

    def make_raw_tensor(self, shape: Sequence[int], acl_dtype: int, data_ptr: int) -> ctypes.c_void_p:
        ndim = len(shape)
        strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        c_shape = (ctypes.c_int64 * ndim)(*shape)
        c_stride = (ctypes.c_int64 * ndim)(*strides)
        ptr = self.libnnopbase.aclCreateTensor(
            c_shape, ndim, acl_dtype,
            c_stride, 0, ACL_FORMAT_ND,
            c_shape, ndim, ctypes.c_void_p(data_ptr),
        )
        assert ptr, f"aclCreateTensor failed for raw shape={shape}"
        return ctypes.c_void_p(ptr)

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
        get_ws = getattr(self.libopapi, f"{op_name}GetWorkspaceSize")
        exec_fn = getattr(self.libopapi, op_name)
        c_args, c_types, owned = [], [], []
        for kind, val in args:
            if kind == "t":
                tp = self.make_tensor(val)
                owned.append(tp)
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
            self.destroy_tensors(owned)

    def memcpy_h2d(self, dst_ptr: int, src_cpu: torch.Tensor) -> None:
        src_cpu = src_cpu.contiguous()
        nbytes = src_cpu.numel() * src_cpu.element_size()
        rc = self.libacl.aclrtMemcpy(
            ctypes.c_void_p(dst_ptr), nbytes,
            ctypes.c_void_p(src_cpu.data_ptr()), nbytes,
            ACL_MEMCPY_HOST_TO_DEVICE,
        )
        assert rc == 0, f"aclrtMemcpy H2D ({nbytes} B) failed: {rc}"

    def capture_graph(self, stream_ptr: int, record_fn) -> ctypes.c_void_p:
        rc = self.libacl.aclmdlRICaptureBegin(ctypes.c_void_p(stream_ptr), ACL_MODEL_RI_CAPTURE_MODE_RELAXED)
        assert rc == 0, f"aclmdlRICaptureBegin failed: {rc}"
        try:
            record_fn()
        except BaseException:
            ri_tmp = ctypes.c_void_p(0)
            self.libacl.aclmdlRICaptureEnd(ctypes.c_void_p(stream_ptr), ctypes.byref(ri_tmp))
            if ri_tmp.value:
                self.libacl.aclmdlRIDestroy(ri_tmp)
            raise
        ri = ctypes.c_void_p(0)
        rc = self.libacl.aclmdlRICaptureEnd(ctypes.c_void_p(stream_ptr), ctypes.byref(ri))
        assert rc == 0 and ri.value, f"aclmdlRICaptureEnd failed: rc={rc}, ri={ri.value}"
        return ri

    def replay_graph(self, ri: ctypes.c_void_p, stream_ptr: int) -> None:
        rc = self.libacl.aclmdlRIExecuteAsync(ri, ctypes.c_void_p(stream_ptr))
        assert rc == 0, f"aclmdlRIExecuteAsync failed: {rc}"

    def destroy_graph(self, ri: ctypes.c_void_p) -> None:
        if ri and ri.value:
            rc = self.libacl.aclmdlRIDestroy(ri)
            assert rc == 0, f"aclmdlRIDestroy failed: {rc}"

    def time_stream_fn(self, stream_ptr: int, fn, iters: int) -> float:
        """Return average latency in microseconds over `iters` back-to-back calls on `stream_ptr`."""
        ev_s = ctypes.c_void_p(0)
        ev_e = ctypes.c_void_p(0)
        assert self.libacl.aclrtCreateEvent(ctypes.byref(ev_s)) == 0
        assert self.libacl.aclrtCreateEvent(ctypes.byref(ev_e)) == 0
        try:
            assert self.libacl.aclrtRecordEvent(ev_s, ctypes.c_void_p(stream_ptr)) == 0
            for _ in range(iters):
                fn()
            assert self.libacl.aclrtRecordEvent(ev_e, ctypes.c_void_p(stream_ptr)) == 0
            assert self.libacl.aclrtSynchronizeEvent(ev_e) == 0
            ms = ctypes.c_float(0.0)
            assert self.libacl.aclrtEventElapsedTime(ctypes.byref(ms), ev_s, ev_e) == 0
            return (ms.value * 1000.0) / iters
        finally:
            self.libacl.aclrtDestroyEvent(ev_s)
            self.libacl.aclrtDestroyEvent(ev_e)


# ==============================================================================
# L1: Exhaustive Single-NPU Host Contracts (InferShape + Tiling)
# ==============================================================================

def run_l1_host_contracts(dev_id: int, opapi_path: str):
    print(f"[L1] Running exhaustive P2P Host contracts on npu:{dev_id} ...")
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    runner = AclnnRunner(opapi_path)

    passed = 0

    def expect_reject(desc: str, op_name: str, args: Sequence[Tuple[str, object]]):
        nonlocal passed
        runner.call(op_name, args, expect_fail=True)
        passed += 1

    # --- AllreduceAddRmsNorm ---
    x_ok = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    res_ok = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    gam_ok = torch.randn((2048,), dtype=torch.bfloat16, device=dev)
    ipc_ok = torch.zeros((AR_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=dev)
    gen_ok = torch.zeros((512,), dtype=torch.int64, device=dev)
    y_ok = torch.empty_like(x_ok)
    ro_ok = torch.empty_like(x_ok)

    # Dtype rejections (every tensor input/output)
    expect_reject("AR fp16 x", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok.half()), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", ipc_ok), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR fp16 res", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok.half()), ("t", gam_ok), ("t", ipc_ok), ("t", ipc_ok), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR fp16 gamma", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok.half()), ("t", ipc_ok), ("t", ipc_ok), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR int32 local_ipc", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", torch.zeros((AR_PEER_STRIDE_BYTES // 4,), dtype=torch.int32, device=dev)),
        ("t", None), ("t", gen_ok), ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR int32 peer_ipc", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok),
        ("t", torch.zeros((AR_PEER_STRIDE_BYTES // 4,), dtype=torch.int32, device=dev)), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR int32 local_gen", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", None),
        ("t", torch.zeros((512,), dtype=torch.int32, device=dev)), ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR fp16 y_out", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok.half()), ("t", ro_ok)])
    expect_reject("AR fp16 res_out", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok.half())])

    # Shape & range rejections
    bad_h = torch.randn((2, 1024), dtype=torch.bfloat16, device=dev)
    expect_reject("AR H!=2048", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", bad_h), ("t", bad_h), ("t", gam_ok), ("t", ipc_ok), ("t", ipc_ok), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty_like(bad_h)), ("t", torch.empty_like(bad_h))])
    expect_reject("AR res elem mismatch", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", torch.randn((2, 2048), dtype=torch.bfloat16, device=dev)), ("t", gam_ok),
        ("t", ipc_ok), ("t", None), ("t", gen_ok), ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR gamma!=2048", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", torch.randn((1024,), dtype=torch.bfloat16, device=dev)),
        ("t", ipc_ok), ("t", None), ("t", gen_ok), ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    # Empty tensor (T=0): CANN ACLNN short-circuits empty inputs as a safe zero-kernel no-op
    x_t0 = torch.empty((0, 2048), dtype=torch.bfloat16, device=dev)
    runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_t0), ("t", x_t0), ("t", gam_ok), ("t", ipc_ok), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty_like(x_t0)), ("t", torch.empty_like(x_t0))])
    torch.npu.synchronize()
    assert (gen_ok.cpu() == 0).all(), "AR T=0 no-op unexpectedly mutated local_gen"
    x_t65 = torch.randn((65, 2048), dtype=torch.bfloat16, device=dev)
    expect_reject("AR T=65 > 64", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_t65), ("t", x_t65), ("t", gam_ok), ("t", ipc_ok), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty_like(x_t65)), ("t", torch.empty_like(x_t65))])
    expect_reject("AR y_out shape mismatch", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", torch.empty((2, 2048), dtype=torch.bfloat16, device=dev)), ("t", ro_ok)])

    # Buffer capacity rejections (exact off-by-1 byte!)
    ar_ipc_short = torch.zeros((AR_PEER_STRIDE_BYTES - 1,), dtype=torch.uint8, device=dev)
    expect_reject("AR local_ipc short by 1B (Key2)", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ar_ipc_short), ("t", None), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR peer_ipc short by 1B (Key1)", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", ar_ipc_short), ("t", gen_ok),
        ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])
    expect_reject("AR local_gen too small (16 < 28 for T=4)", "aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", x_ok), ("t", res_ok), ("t", gam_ok), ("t", ipc_ok), ("t", None),
        ("t", torch.zeros((16,), dtype=torch.int64, device=dev)), ("f64", 1e-6), ("t", y_ok), ("t", ro_ok)])

    # --- AllgatherDim1 ---
    ag_x = torch.randn((4, 256), dtype=torch.bfloat16, device=dev)
    ag_ipc = torch.zeros((AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=dev)
    ag_gen = torch.zeros((1024,), dtype=torch.int64, device=dev)
    ag_out2 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)

    # Dtype rejections
    expect_reject("AG fp16 x", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x.half()), ("t", ag_ipc), ("t", None), ("t", ag_gen), ("i64", -2), ("t", ag_out2)])
    expect_reject("AG int32 local_ipc", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", torch.zeros((AG_PEER_STRIDE_BYTES // 4,), dtype=torch.int32, device=dev)),
        ("t", None), ("t", ag_gen), ("i64", -2), ("t", ag_out2)])
    expect_reject("AG int32 peer_ipc", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", torch.zeros((AG_PEER_STRIDE_BYTES // 4,), dtype=torch.int32, device=dev)),
        ("t", ag_gen), ("i64", 0), ("t", ag_out2)])
    expect_reject("AG int32 local_gen", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", None), ("t", torch.zeros((1024,), dtype=torch.int32, device=dev)),
        ("i64", -2), ("t", ag_out2)])
    expect_reject("AG fp16 out", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", None), ("t", ag_gen), ("i64", -2), ("t", ag_out2.half())])

    # Shape / alignment / slot capacity rejections
    expect_reject("AG 3D x", "aclnnXllmP2pAllgatherDim1", [
        ("t", torch.randn((2, 2, 256), dtype=torch.bfloat16, device=dev)), ("t", ag_ipc), ("t", None),
        ("t", ag_gen), ("i64", -2), ("t", torch.empty((2, 2, 512), dtype=torch.bfloat16, device=dev))])
    # Empty tensor (T=0): CANN ACLNN short-circuits empty inputs as a safe zero-kernel no-op
    runner.call("aclnnXllmP2pAllgatherDim1", [
        ("t", torch.empty((0, 256), dtype=torch.bfloat16, device=dev)), ("t", ag_ipc), ("t", None),
        ("t", ag_gen), ("i64", -2), ("t", torch.empty((0, 512), dtype=torch.bfloat16, device=dev))])
    torch.npu.synchronize()
    assert (ag_gen.cpu() == 0).all(), "AG T=0 no-op unexpectedly mutated local_gen"
    expect_reject("AG C%16!=0", "aclnnXllmP2pAllgatherDim1", [
        ("t", torch.randn((4, 24), dtype=torch.bfloat16, device=dev)), ("t", ag_ipc), ("t", ag_ipc),
        ("t", ag_gen), ("i64", 0), ("t", torch.empty((4, 48), dtype=torch.bfloat16, device=dev))])
    expect_reject("AG T*C > 8,388,608", "aclnnXllmP2pAllgatherDim1", [
        ("t", torch.empty((4097, 2048), dtype=torch.bfloat16, device=dev)), ("t", ag_ipc), ("t", None),
        ("t", ag_gen), ("i64", -2), ("t", torch.empty((4097, 4096), dtype=torch.bfloat16, device=dev))])
    expect_reject("AG out shape mismatch", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", None), ("t", ag_gen), ("i64", -2),
        ("t", torch.empty((4, 256), dtype=torch.bfloat16, device=dev))])

    # Rank contract rejections (Key 1 vs Key 2)
    for bad_r in (-2, -1, 2):
        expect_reject(f"AG Key1 rank={bad_r}", "aclnnXllmP2pAllgatherDim1", [
            ("t", ag_x), ("t", ag_ipc), ("t", ag_ipc), ("t", ag_gen), ("i64", bad_r), ("t", ag_out2)])
    for bad_r in (-1, 2, -9, -(1 << 63)):
        expect_reject(f"AG Key2 rank={bad_r}", "aclnnXllmP2pAllgatherDim1", [
            ("t", ag_x), ("t", ag_ipc), ("t", None), ("t", ag_gen), ("i64", bad_r), ("t", ag_out2)])

    # Buffer capacity rejections (off-by-1 byte + TP4 multi-peer size check)
    ag_ipc_short = torch.zeros((AG_PEER_STRIDE_BYTES - 1,), dtype=torch.uint8, device=dev)
    expect_reject("AG local_ipc short by 1B", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc_short), ("t", None), ("t", ag_gen), ("i64", -2), ("t", ag_out2)])
    expect_reject("AG peer_ipc short by 1B", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", ag_ipc_short), ("t", ag_gen), ("i64", 0), ("t", ag_out2)])
    expect_reject("AG TP4 local_ipc too small for 3 peers", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", torch.zeros((2 * AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=dev)),
        ("t", None), ("t", ag_gen), ("i64", -4), ("t", torch.empty((4, 1024), dtype=torch.bfloat16, device=dev))])
    expect_reject("AG local_gen too small (16)", "aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x), ("t", ag_ipc), ("t", None), ("t", torch.zeros((16,), dtype=torch.int64, device=dev)),
        ("i64", -2), ("t", ag_out2)])

    print(f"  [PASS] L1 Host Contracts: {passed}/{passed} negative contracts strictly rejected!")


# ==============================================================================
# L2 + L3: Direct-IPC Key 1 TP2 Full Coverage (Accuracy + Wrap + ACLGraph)
# ==============================================================================

def run_l2_l3_direct_ipc_tp2(devices: List[int], opapi_path: str):
    assert len(devices) == 2, f"Direct-IPC Key 1 requires exactly 2 devices, got {devices}"
    d0, d1 = devices
    print(f"\n[L2+L3] Running Direct-IPC Key 1 TP2 full coverage on devices {d0}, {d1} ...")

    runner = AclnnRunner(opapi_path)
    torch.npu.set_device(d0)
    rc0 = runner.libacl.aclrtDeviceEnablePeerAccess(d1, 0)
    torch.npu.set_device(d1)
    rc1 = runner.libacl.aclrtDeviceEnablePeerAccess(d0, 0)
    assert rc0 == 0 and rc1 == 0, f"aclrtDeviceEnablePeerAccess({d0}<->{d1}) failed: ({rc0}, {rc1})"

    devs = [torch.device(f"npu:{d0}"), torch.device(f"npu:{d1}")]
    ar_ipc = [torch.zeros((AR_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in devs]
    ag_ipc = [torch.zeros((AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in devs]
    ar_gen = [torch.zeros((512,), dtype=torch.int64, device=d) for d in devs]
    ag_gen = [torch.zeros((1024,), dtype=torch.int64, device=d) for d in devs]
    streams = [torch.npu.Stream(device=d) for d in devs]
    for d in devs:
        torch.npu.synchronize(d)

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

    # 1. AllReduceAddRmsNorm: full shape matrix (T=1, 7, 16, 48, 64) + 3D [2,4,2048] + eps sweep
    ar_cases = [
        ((1, 2048), 1e-6),
        ((7, 2048), 1e-6),
        ((16, 2048), 1e-5),
        ((48, 2048), 1e-6),
        ((64, 2048), 1e-6),       # exercises rCnt=2 on cores 0..15 & rCnt=1 on 16..47
        ((2, 4, 2048), 1e-2),     # 3D shape + non-default eps=1e-2
    ]
    for idx, (shape, eps) in enumerate(ar_cases):
        torch.manual_seed(1100 + idx)
        xs = [torch.randn(shape, dtype=torch.bfloat16) * 0.25 for _ in range(2)]
        res_c = torch.randn(shape, dtype=torch.bfloat16) * 0.25
        gam_c = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
        xd = [xs[r].to(devs[r]) for r in range(2)]
        rd = [res_c.to(devs[r]) for r in range(2)]
        gd = [gam_c.to(devs[r]) for r in range(2)]
        yd = [torch.empty_like(xd[r]) for r in range(2)]
        rod = [torch.empty_like(xd[r]) for r in range(2)]
        for d in devs:
            torch.npu.synchronize(d)
        launch_both(lambda r: runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
            ("t", xd[r]), ("t", rd[r]), ("t", gd[r]),
            ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
            ("f64", eps), ("t", yd[r]), ("t", rod[r]),
        ], stream_ptr=streams[r].npu_stream))
        y_ref, sum_ref = _ar_rms_golden(xs, res_c, gam_c, eps)
        for r in range(2):
            assert (ar_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
            _assert_close_bf16(rod[r], sum_ref, f"Key1_AR{shape}_eps{eps}_r{r}.res")
            _assert_close_bf16(yd[r], y_ref, f"Key1_AR{shape}_eps{eps}_r{r}.y")
        assert torch.equal(rod[0].cpu(), rod[1].cpu()), f"Key1 AR{shape} residual_out differs across ranks!"
        assert torch.equal(yd[0].cpu(), yd[1].cpu()), f"Key1 AR{shape} y_out differs across ranks!"
    print("  [PASS] Key 1 AR+Add+RMSNorm full shape matrix (T=1,7,16,48,64 + 3D + eps) & cross-rank bit-exactness")

    # 2. 8-slot ring buffer wrap-around (24 queued launches without intermediate sync)
    torch.manual_seed(1200)
    xs_ring = [[torch.randn((64, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(2)] for _ in range(24)]
    res_ring = [torch.randn((64, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(24)]
    gam_c = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
    xd_ring = [[xs_ring[k][r].to(devs[r]) for r in range(2)] for k in range(24)]
    rd_ring = [[res_ring[k].to(devs[r]) for r in range(2)] for k in range(24)]
    gd = [gam_c.to(devs[r]) for r in range(2)]
    yd = [torch.empty((64, 2048), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
    rod = [torch.empty((64, 2048), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
    for d in devs:
        torch.npu.synchronize(d)
    def _ring24(r):
        for k in range(24):
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", xd_ring[k][r]), ("t", rd_ring[k][r]), ("t", gd[r]),
                ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
                ("f64", 1e-6), ("t", yd[r]), ("t", rod[r]),
            ], stream_ptr=streams[r].npu_stream)
    launch_both(_ring24)
    y_ref, sum_ref = _ar_rms_golden(xs_ring[-1], res_ring[-1], gam_c, 1e-6)
    for r in range(2):
        assert (ar_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
        _assert_close_bf16(rod[r], sum_ref, f"Key1_AR_ring24_r{r}.res")
        _assert_close_bf16(yd[r], y_ref, f"Key1_AR_ring24_r{r}.y")
    assert torch.equal(rod[0].cpu(), rod[1].cpu()) and torch.equal(yd[0].cpu(), yd[1].cpu())
    print("  [PASS] Key 1 AR+Add+RMSNorm 8-slot ring 24x queued wrap-around (3 full revolutions)")

    # 3. Unsigned 64-bit generation counter wrap-around (INT64_MAX->INT64_MIN and -1->0->1)
    for tag, init_gen in (("INT64_MAX", (1 << 63) - 3), ("UINT64_MAX", -3)):
        flag_seed = init_gen - 8
        gen_cpu = torch.zeros((512,), dtype=torch.int64)
        gen_cpu.view(-1, 8)[:, 0] = init_gen
        flag_cpu = torch.full((AR_FLAG_I64_PER_PEER,), flag_seed, dtype=torch.int64)
        for r in range(2):
            torch.npu.set_device(devices[r])
            ar_gen[r].copy_(gen_cpu.to(devs[r]))
            runner.memcpy_h2d(ar_ipc[r].data_ptr() + AR_DATA_BYTES_PER_PEER, flag_cpu)
            torch.npu.synchronize(devs[r])
        def _wrap10(r):
            for k in range(10):
                runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                    ("t", xd_ring[k][r]), ("t", rd_ring[k][r]), ("t", gd[r]),
                    ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
                    ("f64", 1e-6), ("t", yd[r]), ("t", rod[r]),
                ], stream_ptr=streams[r].npu_stream)
        launch_both(_wrap10)
        y_ref, sum_ref = _ar_rms_golden(xs_ring[9], res_ring[9], gam_c, 1e-6)
        for r in range(2):
            assert (ar_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
            _assert_close_bf16(yd[r], y_ref, f"Key1_AR_wrap_{tag}_r{r}.y")
    # Reset AR ring/gen to clean zero state
    for r in range(2):
        ar_ipc[r].zero_()
        ar_gen[r].zero_()
        torch.npu.synchronize(devs[r])
    print("  [PASS] Key 1 AR+Add+RMSNorm unsigned gen wrap-around (INT64_MAX->INT64_MIN & -1->0->1)")

    # 4. A07 Adversarial Cancellation Symmetry
    xd_adv = [
        torch.full((4, 2048), float(1 << 24), dtype=torch.bfloat16, device=devs[0]),
        torch.full((4, 2048), -float(1 << 24), dtype=torch.bfloat16, device=devs[1]),
    ]
    rd_adv = [torch.ones((4, 2048), dtype=torch.bfloat16, device=d) for d in devs]
    gd_adv = [torch.zeros((2048,), dtype=torch.bfloat16, device=d) for d in devs]
    yd_adv = [torch.empty_like(xd_adv[r]) for r in range(2)]
    rod_adv = [torch.empty_like(xd_adv[r]) for r in range(2)]
    for d in devs:
        torch.npu.synchronize(d)
    launch_both(lambda r: runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", xd_adv[r]), ("t", rd_adv[r]), ("t", gd_adv[r]),
        ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
        ("f64", 1e-6), ("t", yd_adv[r]), ("t", rod_adv[r]),
    ], stream_ptr=streams[r].npu_stream))
    for r in range(2):
        assert torch.all(rod_adv[r].float().cpu() == 1.0)
    assert torch.equal(yd_adv[0].cpu(), yd_adv[1].cpu())
    print("  [PASS] Key 1 A07 adversarial cancellation bit-exact rank symmetry")

    # 5. AllGatherDim1: full shape matrix incl. myElems==0, non-pow2 row-crossing, multi-tile ping-pong & exact max slot!
    ag_shapes = [
        (1, 16),        # myElems == 0 on idle cores
        (7, 48),        # odd T, non-pow2 C, row-crossing
        (37, 80),       # prime T, non-pow2 C, row-crossing
        (32, 512),      # standard single-tile
        (1024, 4096),   # 4,194,304 elems -> ~87K/core -> 3-tile double-buffer ping-pong!
        (4096, 2048),   # 8,388,608 elems == EXACT MAX SLOT CAPACITY (16 MiB), 6-tile ping-pong!
    ]
    for idx, (T, C) in enumerate(ag_shapes):
        torch.manual_seed(1300 + idx)
        xs = [torch.randn((T, C), dtype=torch.bfloat16) for _ in range(2)]
        xd = [xs[r].to(devs[r]) for r in range(2)]
        od = [torch.empty((T, 2 * C), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
        for d in devs:
            torch.npu.synchronize(d)
        launch_both(lambda r: runner.call("aclnnXllmP2pAllgatherDim1", [
            ("t", xd[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
            ("i64", r), ("t", od[r]),
        ], stream_ptr=streams[r].npu_stream))
        ref = torch.cat(xs, dim=1)
        for r in range(2):
            assert torch.equal(od[r].cpu(), ref), f"Key1 AG({T},{C}) mismatch on rank {r}"
            assert (ag_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
    print("  [PASS] Key 1 AllGatherDim1 full shape matrix (myElems=0, row-crossing, 3-tile ping-pong, max 8.39M slot)")

    # 6. AllGatherDim1 A05b 20x queued sandwich + unsigned gen wrap-around
    torch.manual_seed(1400)
    xs_big = [torch.randn((64, 512), dtype=torch.bfloat16) for _ in range(2)]
    xs_tiny = [torch.randn((1, 16), dtype=torch.bfloat16) for _ in range(2)]
    xd_big = [xs_big[r].to(devs[r]) for r in range(2)]
    xd_tiny = [xs_tiny[r].to(devs[r]) for r in range(2)]
    od_big = [torch.empty((64, 1024), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
    od_tiny = [torch.empty((1, 32), dtype=torch.bfloat16, device=devs[r]) for r in range(2)]
    for d in devs:
        torch.npu.synchronize(d)
    def _ag_sandwich(r):
        for _ in range(20):
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_big[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
                ("i64", r), ("t", od_big[r]),
            ], stream_ptr=streams[r].npu_stream)
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_tiny[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
                ("i64", r), ("t", od_tiny[r]),
            ], stream_ptr=streams[r].npu_stream)
    launch_both(_ag_sandwich)
    ref_big, ref_tiny = torch.cat(xs_big, dim=1), torch.cat(xs_tiny, dim=1)
    for r in range(2):
        assert torch.equal(od_big[r].cpu(), ref_big) and torch.equal(od_tiny[r].cpu(), ref_tiny)
        assert (ag_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()

    for tag, init_gen in (("INT64_MAX", (1 << 63) - 3), ("UINT64_MAX", -3)):
        flag_seed = init_gen - 4
        gen_cpu = torch.zeros((1024,), dtype=torch.int64)
        gen_cpu.view(-1, 8)[:, 0] = init_gen
        flag_cpu = torch.full((AG_FLAG_I64_PER_PEER,), flag_seed, dtype=torch.int64)
        for r in range(2):
            torch.npu.set_device(devices[r])
            ag_gen[r].copy_(gen_cpu.to(devs[r]))
            runner.memcpy_h2d(ag_ipc[r].data_ptr() + AG_DATA_BYTES_PER_PEER, flag_cpu)
            torch.npu.synchronize(devs[r])
        launch_both(lambda r: [
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_big[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
                ("i64", r), ("t", od_big[r]),
            ], stream_ptr=streams[r].npu_stream) for _ in range(6)
        ])
        for r in range(2):
            assert torch.equal(od_big[r].cpu(), ref_big)
            assert (ag_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
    for r in range(2):
        ag_ipc[r].zero_()
        ag_gen[r].zero_()
        torch.npu.synchronize(devs[r])
    print("  [PASS] Key 1 AllGatherDim1 A05b 20x sandwich & unsigned gen wrap-around")

    # 7. L3: ACLGraph Capture + 100x Replay for BOTH ops on Key 1 Direct-IPC TP2
    # 7a. AllReduceAddRmsNorm ACLGraph
    ar_x_g = [torch.randn((16, 2048), dtype=torch.bfloat16, device=d) * 0.25 for d in devs]
    ar_r_g = [torch.randn((16, 2048), dtype=torch.bfloat16, device=d) * 0.25 for d in devs]
    ar_g_g = [torch.randn((2048,), dtype=torch.bfloat16, device=d) * 0.1 for d in devs]
    ar_y_g = [torch.empty_like(ar_x_g[r]) for r in range(2)]
    ar_ro_g = [torch.empty_like(ar_x_g[r]) for r in range(2)]
    for d in devs:
        torch.npu.synchronize(d)
    # Warmup 1 eager step before capture
    launch_both(lambda r: runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
        ("t", ar_x_g[r]), ("t", ar_r_g[r]), ("t", ar_g_g[r]),
        ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
        ("f64", 1e-6), ("t", ar_y_g[r]), ("t", ar_ro_g[r]),
    ], stream_ptr=streams[r].npu_stream))

    ar_ris = [None, None]
    def _cap_ar(r):
        ar_ris[r] = runner.capture_graph(streams[r].npu_stream, lambda: runner.call(
            "aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", ar_x_g[r]), ("t", ar_r_g[r]), ("t", ar_g_g[r]),
                ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
                ("f64", 1e-6), ("t", ar_y_g[r]), ("t", ar_ro_g[r]),
            ], stream_ptr=streams[r].npu_stream,
        ))
    launch_both(_cap_ar)

    check_steps = {0, 1, 7, 8, 9, 50, 99}
    gam_ref_cpu = ar_g_g[0].cpu()
    for r in range(2):
        ar_g_g[r].copy_(gam_ref_cpu.to(devs[r]))
        torch.npu.synchronize(devs[r])
    try:
        for step in range(100):
            if step in check_steps:
                for r in range(2):
                    streams[r].synchronize()
                torch.manual_seed(2000 + step)
                xs_s = [torch.randn((16, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(2)]
                res_s = torch.randn((16, 2048), dtype=torch.bfloat16) * 0.25
                for r in range(2):
                    ar_x_g[r].copy_(xs_s[r].to(devs[r]))
                    ar_r_g[r].copy_(res_s.to(devs[r]))
                    torch.npu.synchronize(devs[r])
            launch_both(lambda r: runner.replay_graph(ar_ris[r], streams[r].npu_stream))
            if step in check_steps:
                y_ref, sum_ref = _ar_rms_golden(xs_s, res_s, gam_ref_cpu, 1e-6)
                for r in range(2):
                    _assert_close_bf16(ar_ro_g[r], sum_ref, f"Key1_ACLGraph_AR_step{step}_r{r}.res")
                    _assert_close_bf16(ar_y_g[r], y_ref, f"Key1_ACLGraph_AR_step{step}_r{r}.y")
                assert torch.equal(ar_ro_g[0].cpu(), ar_ro_g[1].cpu()) and torch.equal(ar_y_g[0].cpu(), ar_y_g[1].cpu())
        for r in range(2):
            assert (ar_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
    finally:
        for r in range(2):
            torch.npu.set_device(devices[r])
            if ar_ris[r] is not None:
                runner.destroy_graph(ar_ris[r])

    # 7b. AllGatherDim1 ACLGraph
    ag_x_g = [torch.randn((32, 512), dtype=torch.bfloat16, device=d) for d in devs]
    ag_o_g = [torch.empty((32, 1024), dtype=torch.bfloat16, device=d) for d in devs]
    for d in devs:
        torch.npu.synchronize(d)
    launch_both(lambda r: runner.call("aclnnXllmP2pAllgatherDim1", [
        ("t", ag_x_g[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
        ("i64", r), ("t", ag_o_g[r]),
    ], stream_ptr=streams[r].npu_stream))

    ag_ris = [None, None]
    def _cap_ag(r):
        ag_ris[r] = runner.capture_graph(streams[r].npu_stream, lambda: runner.call(
            "aclnnXllmP2pAllgatherDim1", [
                ("t", ag_x_g[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
                ("i64", r), ("t", ag_o_g[r]),
            ], stream_ptr=streams[r].npu_stream,
        ))
    launch_both(_cap_ag)
    try:
        for step in range(100):
            if step in check_steps:
                for r in range(2):
                    streams[r].synchronize()
                torch.manual_seed(2500 + step)
                xs_s = [torch.randn((32, 512), dtype=torch.bfloat16) for _ in range(2)]
                for r in range(2):
                    ag_x_g[r].copy_(xs_s[r].to(devs[r]))
                    torch.npu.synchronize(devs[r])
            launch_both(lambda r: runner.replay_graph(ag_ris[r], streams[r].npu_stream))
            if step in check_steps:
                ref = torch.cat(xs_s, dim=1)
                for r in range(2):
                    assert torch.equal(ag_o_g[r].cpu(), ref), f"Key1_ACLGraph_AG_step{step}_r{r} mismatch"
        for r in range(2):
            assert (ag_gen[r].cpu().view(-1, 8)[:, 1] == 0).all()
    finally:
        for r in range(2):
            torch.npu.set_device(devices[r])
            if ag_ris[r] is not None:
                runner.destroy_graph(ag_ris[r])

    print("  [PASS] L3 Key 1 ACLGraph capture + 100x replay verified for BOTH AR+Add+RMSNorm and AllGatherDim1")


# ==============================================================================
# ACLSHMEM C ABI Helpers (184-byte aclshmemx_init_attr_t)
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


assert ctypes.sizeof(AclshmemxInitAttr) == 184


def _init_aclshmem(shmem_path: str, rank: int, world_size: int, ip_port: str):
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
    heap_mb = max(128, n_peers * 48)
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
    return libshmem


# ==============================================================================
# L2 + L3: Native ACLSHMEM Key 2 Multi-NPU Coverage (TP2 / TP4 / TP8)
# ==============================================================================

def _multi_worker(rank: int, devices: List[int], ip_port: str, opapi_path: str, shmem_path: str, hash_q):
    world_size = len(devices)
    n_peers = world_size - 1
    dev_id = devices[rank]
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    runner = AclnnRunner(opapi_path)
    libshmem = _init_aclshmem(shmem_path, rank, world_size, ip_port)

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

    def _report_hash(tag: str, t: torch.Tensor):
        hash_q.put((tag, rank, _tensor_sha256(t)))

    try:
        # 1. AllReduceAddRmsNorm: full shape matrix (T=1,7,16,48,64 + 3D + eps sweep) + cross-rank SHA256
        ar_cases = [
            ((1, 2048), 1e-6),
            ((7, 2048), 1e-6),
            ((16, 2048), 1e-5),
            ((48, 2048), 1e-6),
            ((64, 2048), 1e-6),
            ((2, 4, 2048), 1e-2),
        ]
        for idx, (shape, eps) in enumerate(ar_cases):
            torch.manual_seed(3100 + idx)
            all_x = [torch.randn(shape, dtype=torch.bfloat16) * 0.25 for _ in range(world_size)]
            res_c = torch.randn(shape, dtype=torch.bfloat16) * 0.25
            gam_c = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
            x_d, res_d, gam_d = all_x[rank].to(dev), res_c.to(dev), gam_c.to(dev)
            y_d, ro_d = torch.empty_like(x_d), torch.empty_like(x_d)
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", x_d), ("t", res_d), ("t", gam_d),
                ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                ("f64", eps), ("t", y_d), ("t", ro_d),
            ])
            torch.npu.synchronize()
            assert (ar_gen.cpu().view(-1, 8)[:, 1] == 0).all()
            y_ref, sum_ref = _ar_rms_golden(all_x, res_c, gam_c, eps)
            _assert_close_bf16(ro_d, sum_ref, f"TP{world_size}_AR{shape}_r{rank}.res")
            _assert_close_bf16(y_d, y_ref, f"TP{world_size}_AR{shape}_r{rank}.y")
            _report_hash(f"AR_{shape}_res", ro_d)
            _report_hash(f"AR_{shape}_y", y_d)
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AR+Add+RMSNorm full shape matrix (T=1,7,16,48,64 + 3D + eps)")

        # 2. 8-slot ring buffer wrap-around (24 queued launches without intermediate sync)
        torch.manual_seed(3200)
        xs_ring = [[torch.randn((64, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(world_size)] for _ in range(24)]
        res_ring = [torch.randn((64, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(24)]
        gam_c = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
        xd_ring = [xs_ring[k][rank].to(dev) for k in range(24)]
        rd_ring = [res_ring[k].to(dev) for k in range(24)]
        gam_d = gam_c.to(dev)
        y_d = torch.empty((64, 2048), dtype=torch.bfloat16, device=dev)
        ro_d = torch.empty((64, 2048), dtype=torch.bfloat16, device=dev)
        for k in range(24):
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", xd_ring[k]), ("t", rd_ring[k]), ("t", gam_d),
                ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                ("f64", 1e-6), ("t", y_d), ("t", ro_d),
            ])
        torch.npu.synchronize()
        assert (ar_gen.cpu().view(-1, 8)[:, 1] == 0).all()
        y_ref, sum_ref = _ar_rms_golden(xs_ring[-1], res_ring[-1], gam_c, 1e-6)
        _assert_close_bf16(ro_d, sum_ref, f"TP{world_size}_AR_ring24_r{rank}.res")
        _assert_close_bf16(y_d, y_ref, f"TP{world_size}_AR_ring24_r{rank}.y")
        _report_hash("AR_ring24_res", ro_d)
        _report_hash("AR_ring24_y", y_d)
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AR+Add+RMSNorm 8-slot ring 24x queued wrap-around")

        # 3. Unsigned generation wrap-around (INT64_MAX->INT64_MIN and -1->0->1)
        for tag, init_gen in (("INT64_MAX", (1 << 63) - 3), ("UINT64_MAX", -3)):
            flag_seed = init_gen - 8
            gen_cpu = torch.zeros((512,), dtype=torch.int64)
            gen_cpu.view(-1, 8)[:, 0] = init_gen
            ar_gen.copy_(gen_cpu.to(dev))
            flag_cpu = torch.full((n_peers * AR_FLAG_I64_PER_PEER,), flag_seed, dtype=torch.int64)
            runner.memcpy_h2d(ar_ptr + n_peers * AR_DATA_BYTES_PER_PEER, flag_cpu)
            torch.npu.synchronize()
            libshmem.aclshmem_barrier_all()
            for k in range(10):
                runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                    ("t", xd_ring[k]), ("t", rd_ring[k]), ("t", gam_d),
                    ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                    ("f64", 1e-6), ("t", y_d), ("t", ro_d),
                ])
            torch.npu.synchronize()
            assert (ar_gen.cpu().view(-1, 8)[:, 1] == 0).all()
            y_ref, _ = _ar_rms_golden(xs_ring[9], res_ring[9], gam_c, 1e-6)
            _assert_close_bf16(y_d, y_ref, f"TP{world_size}_AR_wrap_{tag}_r{rank}.y")
        runner.libacl.aclrtMemset(ctypes.c_void_p(ar_ptr), ar_bytes, 0, ar_bytes)
        ar_gen.zero_()
        torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AR+Add+RMSNorm unsigned gen wrap-around (INT64_MAX & UINT64_MAX)")

        # 4. A07 Adversarial Cancellation (Case A: adjacent rank0+rank1; Case B: non-adjacent rank0+rank2 for TP4/8)
        if rank == 0:
            x_adv = torch.full((4, 2048), float(1 << 24), dtype=torch.bfloat16, device=dev)
        elif rank == 1:
            x_adv = torch.full((4, 2048), -float(1 << 24), dtype=torch.bfloat16, device=dev)
        else:
            x_adv = torch.zeros((4, 2048), dtype=torch.bfloat16, device=dev)
        res_adv = torch.ones((4, 2048), dtype=torch.bfloat16, device=dev)
        gam_adv = torch.zeros((2048,), dtype=torch.bfloat16, device=dev)
        y_adv, ro_adv = torch.empty_like(x_adv), torch.empty_like(x_adv)
        runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
            ("t", x_adv), ("t", res_adv), ("t", gam_adv),
            ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
            ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
        ])
        torch.npu.synchronize()
        assert torch.all(ro_adv.float().cpu() == 1.0), f"[rank {rank}] A07 Case A failed"
        _report_hash("A07_adj_res", ro_adv)
        _report_hash("A07_adj_y", y_adv)

        if world_size >= 4:
            # Non-adjacent cancellation: rank0=+2^24, rank1=0.25, rank2=-2^24, rank3=0.75, others=0.125
            val = float(1 << 24) if rank == 0 else (-float(1 << 24) if rank == 2 else (0.25 if rank == 1 else (0.75 if rank == 3 else 0.125)))
            x_adv2 = torch.full((4, 2048), val, dtype=torch.bfloat16, device=dev)
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", x_adv2), ("t", res_adv), ("t", gam_adv),
                ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
            ])
            torch.npu.synchronize()
            _report_hash("A07_nonadj_res", ro_adv)
            _report_hash("A07_nonadj_y", y_adv)
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} A07 adversarial cancellation (adjacent + non-adjacent rank-order symmetry)")

        # 5. AR Device Sticky Error Codes: kErrCommInit(1), kErrBufferTooSmall(2), sticky preservation
        # 5a. Non-symmetric HBM buffer -> kErrCommInit == 1
        bad_nonsym = torch.zeros((ar_bytes,), dtype=torch.uint8, device=dev)
        gen_e1 = torch.zeros((512,), dtype=torch.int64, device=dev)
        runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
            ("t", x_adv), ("t", res_adv), ("t", gam_adv),
            ("t", bad_nonsym), ("t", None), ("t", gen_e1),
            ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
        ])
        torch.npu.synchronize()
        e1 = int(gen_e1.cpu().view(-1, 8)[0, 1].item())
        assert e1 == 1, f"[rank {rank}] AR kErrCommInit expected 1, got {e1}"

        # 5b. Buffer too small for peerCount (TP4/TP8: wrap symmetric ar_ptr as 1 peer) -> kErrBufferTooSmall == 2
        if world_size >= 4:
            ar_ipc_1p = runner.make_raw_tensor([AR_PEER_STRIDE_BYTES], ACL_UINT8, ar_ptr)
            gen_e2 = torch.zeros((512,), dtype=torch.int64, device=dev)
            try:
                runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                    ("t", x_adv), ("t", res_adv), ("t", gam_adv),
                    ("raw", ar_ipc_1p), ("t", None), ("t", gen_e2),
                    ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
                ])
                torch.npu.synchronize()
            finally:
                runner.destroy_tensors([ar_ipc_1p])
            e2 = int(gen_e2.cpu().view(-1, 8)[0, 1].item())
            assert e2 == 2, f"[rank {rank}] AR kErrBufferTooSmall expected 2, got {e2}"
            # Verify sticky preservation across a subsequent valid call (err slot stays 2 until caller clears!)
            gen_e2.view(-1, 8)[:, 0].copy_(ar_gen.view(-1, 8)[:, 0])
            libshmem.aclshmem_barrier_all()
            runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", x_adv), ("t", res_adv), ("t", gam_adv),
                ("raw", ar_ipc_t), ("t", None), ("t", gen_e2),
                ("f64", 1e-6), ("t", y_adv), ("t", ro_adv),
            ])
            torch.npu.synchronize()
            assert int(gen_e2.cpu().view(-1, 8)[0, 1].item()) == 2, f"[rank {rank}] AR sticky error was overwritten!"
            ar_gen.view(-1, 8)[:, 0].copy_(gen_e2.view(-1, 8)[:, 0])
            torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AR device error codes: kErrCommInit(1), kErrBufferTooSmall(2), sticky preservation")

        # 6. AllGatherDim1: full shape matrix (myElems=0, row-crossing, multi-tile ping-pong, max 8.39M slot) + legacy rank=0/1 on TP2
        ag_shapes = [
            (1, 16),
            (7, 48),
            (37, 80),
            (32, 512),
            (1024, 4096),   # 3-tile double-buffer ping-pong!
            (4096, 2048),   # EXACT max slot 8,388,608 bf16!
        ]
        for idx, (T, C) in enumerate(ag_shapes):
            torch.manual_seed(3300 + idx)
            all_x = [torch.randn((T, C), dtype=torch.bfloat16) for _ in range(world_size)]
            x_d = all_x[rank].to(dev)
            out_d = torch.empty((T, world_size * C), dtype=torch.bfloat16, device=dev)
            # On TP2 also exercise legacy rank in {0, 1} on idx==0
            rank_attr = rank if (world_size == 2 and idx == 0) else -world_size
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", x_d), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen),
                ("i64", rank_attr), ("t", out_d),
            ])
            torch.npu.synchronize()
            assert (ag_gen.cpu().view(-1, 8)[:, 1] == 0).all()
            ref = torch.cat(all_x, dim=1)
            assert torch.equal(out_d.cpu(), ref), f"[rank {rank}] Key2 TP{world_size} AG({T},{C}) mismatch!"
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AllGatherDim1 full shape matrix (myElems=0, row-crossing, ping-pong, max 8.39M slot)")

        # 7. AllGatherDim1 A05b 20x queued sandwich + unsigned gen wrap-around
        torch.manual_seed(3400)
        xs_big = [torch.randn((64, 512), dtype=torch.bfloat16) for _ in range(world_size)]
        xs_tiny = [torch.randn((1, 16), dtype=torch.bfloat16) for _ in range(world_size)]
        xd_big, xd_tiny = xs_big[rank].to(dev), xs_tiny[rank].to(dev)
        od_big = torch.empty((64, world_size * 512), dtype=torch.bfloat16, device=dev)
        od_tiny = torch.empty((1, world_size * 16), dtype=torch.bfloat16, device=dev)
        for _ in range(20):
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_big), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen), ("i64", -world_size), ("t", od_big)])
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_tiny), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen), ("i64", -world_size), ("t", od_tiny)])
        torch.npu.synchronize()
        assert torch.equal(od_big.cpu(), torch.cat(xs_big, dim=1))
        assert torch.equal(od_tiny.cpu(), torch.cat(xs_tiny, dim=1))
        assert (ag_gen.cpu().view(-1, 8)[:, 1] == 0).all()

        for tag, init_gen in (("INT64_MAX", (1 << 63) - 3), ("UINT64_MAX", -3)):
            flag_seed = init_gen - 4
            gen_cpu = torch.zeros((1024,), dtype=torch.int64)
            gen_cpu.view(-1, 8)[:, 0] = init_gen
            ag_gen.copy_(gen_cpu.to(dev))
            flag_cpu = torch.full((n_peers * AG_FLAG_I64_PER_PEER,), flag_seed, dtype=torch.int64)
            runner.memcpy_h2d(ag_ptr + n_peers * AG_DATA_BYTES_PER_PEER, flag_cpu)
            torch.npu.synchronize()
            libshmem.aclshmem_barrier_all()
            for _ in range(6):
                runner.call("aclnnXllmP2pAllgatherDim1", [
                    ("t", xd_big), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen), ("i64", -world_size), ("t", od_big)])
            torch.npu.synchronize()
            assert torch.equal(od_big.cpu(), torch.cat(xs_big, dim=1))
            assert (ag_gen.cpu().view(-1, 8)[:, 1] == 0).all()
        runner.libacl.aclrtMemset(ctypes.c_void_p(ag_ptr), ag_bytes, 0, ag_bytes)
        ag_gen.zero_()
        torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AllGatherDim1 A05b 20x sandwich & unsigned gen wrap-around")

        # 8. AG Device Sticky Error Codes: kErrCommInit(1), A01 kErrWorldMismatch(2) + sentinel tail + sticky preservation
        bad_ag_ns = torch.zeros((ag_bytes,), dtype=torch.uint8, device=dev)
        gen_ag_e1 = torch.zeros((1024,), dtype=torch.int64, device=dev)
        runner.call("aclnnXllmP2pAllgatherDim1", [
            ("t", xd_big), ("t", bad_ag_ns), ("t", None), ("t", gen_ag_e1), ("i64", -world_size), ("t", od_big)])
        torch.npu.synchronize()
        assert int(gen_ag_e1.cpu().view(-1, 8)[0, 1].item()) == 1, f"[rank {rank}] AG kErrCommInit expected 1"

        if world_size >= 4:
            x_sm = torch.ones((4, 256), dtype=torch.bfloat16, device=dev)
            out_guarded = torch.full((4 * world_size * 256,), 7.0, dtype=torch.bfloat16, device=dev)
            wrong_ws = 2 if world_size == 4 else 4
            out_raw = runner.make_raw_tensor([4, wrong_ws * 256], ACL_BF16, out_guarded.data_ptr())
            gen_ag_e2 = torch.zeros((1024,), dtype=torch.int64, device=dev)
            try:
                runner.call("aclnnXllmP2pAllgatherDim1", [
                    ("t", x_sm), ("raw", ag_ipc_t), ("t", None), ("t", gen_ag_e2),
                    ("i64", -wrong_ws), ("raw", out_raw),
                ])
                torch.npu.synchronize()
            finally:
                runner.destroy_tensors([out_raw])
            assert int(gen_ag_e2.cpu().view(-1, 8)[0, 1].item()) == 2, f"[rank {rank}] A01 expected err=2"
            assert torch.all(out_guarded[4 * wrong_ws * 256:].float().cpu() == 7.0), f"[rank {rank}] A01 sentinel corrupted!"
            # Sticky preservation check across a valid call
            gen_ag_e2.view(-1, 8)[:, 0].copy_(ag_gen.view(-1, 8)[:, 0])
            libshmem.aclshmem_barrier_all()
            runner.call("aclnnXllmP2pAllgatherDim1", [
                ("t", xd_big), ("raw", ag_ipc_t), ("t", None), ("t", gen_ag_e2), ("i64", -world_size), ("t", od_big)])
            torch.npu.synchronize()
            assert int(gen_ag_e2.cpu().view(-1, 8)[0, 1].item()) == 2, f"[rank {rank}] AG sticky error overwritten!"
            ag_gen.view(-1, 8)[:, 0].copy_(gen_ag_e2.view(-1, 8)[:, 0])
            torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()
        if rank == 0:
            print(f"  [PASS] Key 2 TP{world_size} AG device error codes: kErrCommInit(1), A01(2)+sentinel, sticky preservation")

        # 9. L3: ACLGraph Capture + 100x Replay for BOTH ops on Key 2 ACLSHMEM
        cap_stream = torch.npu.Stream(device=dev)
        ar_x_g = torch.randn((16, 2048), dtype=torch.bfloat16, device=dev) * 0.25
        ar_r_g = torch.randn((16, 2048), dtype=torch.bfloat16, device=dev) * 0.25
        torch.manual_seed(4000)
        gam_ref_cpu = torch.randn((2048,), dtype=torch.bfloat16) * 0.1
        ar_g_g = gam_ref_cpu.to(dev)
        ar_y_g = torch.empty_like(ar_x_g)
        ar_ro_g = torch.empty_like(ar_x_g)
        torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()

        # Warmup 1 eager step on cap_stream
        runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
            ("t", ar_x_g), ("t", ar_r_g), ("t", ar_g_g),
            ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
            ("f64", 1e-6), ("t", ar_y_g), ("t", ar_ro_g),
        ], stream_ptr=cap_stream.npu_stream)
        cap_stream.synchronize()
        libshmem.aclshmem_barrier_all()

        ar_ri = runner.capture_graph(cap_stream.npu_stream, lambda: runner.call(
            "aclnnXllmP2pAllreduceAddRmsNorm", [
                ("t", ar_x_g), ("t", ar_r_g), ("t", ar_g_g),
                ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                ("f64", 1e-6), ("t", ar_y_g), ("t", ar_ro_g),
            ], stream_ptr=cap_stream.npu_stream,
        ))
        check_steps = {0, 1, 7, 8, 9, 50, 99}
        try:
            for step in range(100):
                if step in check_steps:
                    cap_stream.synchronize()
                    torch.manual_seed(4100 + step)
                    xs_s = [torch.randn((16, 2048), dtype=torch.bfloat16) * 0.25 for _ in range(world_size)]
                    res_s = torch.randn((16, 2048), dtype=torch.bfloat16) * 0.25
                    ar_x_g.copy_(xs_s[rank].to(dev))
                    ar_r_g.copy_(res_s.to(dev))
                    torch.npu.synchronize()
                    libshmem.aclshmem_barrier_all()
                runner.replay_graph(ar_ri, cap_stream.npu_stream)
                if step in check_steps:
                    cap_stream.synchronize()
                    y_ref, sum_ref = _ar_rms_golden(xs_s, res_s, gam_ref_cpu, 1e-6)
                    _assert_close_bf16(ar_ro_g, sum_ref, f"TP{world_size}_ACLGraph_AR_s{step}_r{rank}.res")
                    _assert_close_bf16(ar_y_g, y_ref, f"TP{world_size}_ACLGraph_AR_s{step}_r{rank}.y")
                    _report_hash(f"ACLGraph_AR_s{step}_res", ar_ro_g)
                    _report_hash(f"ACLGraph_AR_s{step}_y", ar_y_g)
            cap_stream.synchronize()
            assert (ar_gen.cpu().view(-1, 8)[:, 1] == 0).all()
        finally:
            runner.destroy_graph(ar_ri)

        # AllGatherDim1 ACLGraph
        ag_x_g = torch.randn((32, 512), dtype=torch.bfloat16, device=dev)
        ag_o_g = torch.empty((32, world_size * 512), dtype=torch.bfloat16, device=dev)
        torch.npu.synchronize()
        libshmem.aclshmem_barrier_all()
        runner.call("aclnnXllmP2pAllgatherDim1", [
            ("t", ag_x_g), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen),
            ("i64", -world_size), ("t", ag_o_g),
        ], stream_ptr=cap_stream.npu_stream)
        cap_stream.synchronize()
        libshmem.aclshmem_barrier_all()

        ag_ri = runner.capture_graph(cap_stream.npu_stream, lambda: runner.call(
            "aclnnXllmP2pAllgatherDim1", [
                ("t", ag_x_g), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen),
                ("i64", -world_size), ("t", ag_o_g),
            ], stream_ptr=cap_stream.npu_stream,
        ))
        try:
            for step in range(100):
                if step in check_steps:
                    cap_stream.synchronize()
                    torch.manual_seed(4500 + step)
                    xs_s = [torch.randn((32, 512), dtype=torch.bfloat16) for _ in range(world_size)]
                    ag_x_g.copy_(xs_s[rank].to(dev))
                    torch.npu.synchronize()
                    libshmem.aclshmem_barrier_all()
                runner.replay_graph(ag_ri, cap_stream.npu_stream)
                if step in check_steps:
                    cap_stream.synchronize()
                    ref = torch.cat(xs_s, dim=1)
                    assert torch.equal(ag_o_g.cpu(), ref), f"TP{world_size}_ACLGraph_AG_s{step}_r{rank} mismatch"
            cap_stream.synchronize()
            assert (ag_gen.cpu().view(-1, 8)[:, 1] == 0).all()
        finally:
            runner.destroy_graph(ag_ri)

        if rank == 0:
            print(f"  [PASS] L3 Key 2 TP{world_size} ACLGraph capture + 100x replay verified for BOTH ops")
        libshmem.aclshmem_barrier_all()
    finally:
        runner.destroy_tensors([ar_ipc_t, ag_ipc_t])
        libshmem.aclshmem_free(ctypes.c_void_p(ar_ptr))
        libshmem.aclshmem_free(ctypes.c_void_p(ag_ptr))
        libshmem.aclshmem_finalize()


def run_l2_l3_aclshmem(devices: List[int], port: int, opapi_path: str, shmem_path: str):
    world_size = len(devices)
    assert world_size in (2, 4, 8), f"Supported world sizes: 2, 4, 8 (got {devices})"
    print(f"\n[L2+L3] Running Native ACLSHMEM Key 2 TP{world_size} full coverage on devices {devices} ...")
    ctx = torch.multiprocessing.get_context("spawn")
    hash_q = ctx.Queue()
    ip_port = f"tcp://127.0.0.1:{port}"
    torch.multiprocessing.spawn(
        _multi_worker,
        args=(devices, ip_port, opapi_path, shmem_path, hash_q),
        nprocs=world_size,
        join=True,
    )
    # Verify bit-exact identical SHA-256 across ALL ranks for every reported tensor!
    by_tag: Dict[str, Dict[int, str]] = {}
    while not hash_q.empty():
        tag, r, h = hash_q.get_nowait()
        by_tag.setdefault(tag, {})[r] = h
    assert by_tag, "No cross-rank hashes collected!"
    for tag, rmap in sorted(by_tag.items()):
        assert len(rmap) == world_size, f"Incomplete hash set for {tag}: got {len(rmap)}/{world_size}"
        uniq = set(rmap.values())
        assert len(uniq) == 1, f"Cross-rank bit-exactness FAILED for {tag}: {rmap}"
    print(f"  [PASS] Cross-rank SHA-256 bit-exactness verified across all {world_size} ranks ({len(by_tag)} tensor checks)")


# ==============================================================================
# L4: Pure Device Kernel Benchmark (Key 1 vs Key 2 vs HCCL Decomposed)
# ==============================================================================

BENCH_AR_TS = (1, 4, 16, 32, 64)
BENCH_AG_SHAPES = ((1, 2048), (16, 2048), (64, 2048), (512, 2048), (1024, 2048))


def _bench_direct_ipc_tp2(
    devices: List[int], opapi_path: str, warmup: int, iters: int
) -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
    """Measure pure-device Key 1 Direct-IPC TP2 latency via ACLGraph replay (zero GIL/ctypes skew)."""
    d0, d1 = devices
    runner = AclnnRunner(opapi_path)
    torch.npu.set_device(d0)
    runner.libacl.aclrtDeviceEnablePeerAccess(d1, 0)
    torch.npu.set_device(d1)
    runner.libacl.aclrtDeviceEnablePeerAccess(d0, 0)
    devs = [torch.device(f"npu:{d0}"), torch.device(f"npu:{d1}")]
    ar_ipc = [torch.zeros((AR_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in devs]
    ag_ipc = [torch.zeros((AG_PEER_STRIDE_BYTES,), dtype=torch.uint8, device=d) for d in devs]
    ar_gen = [torch.zeros((512,), dtype=torch.int64, device=d) for d in devs]
    ag_gen = [torch.zeros((1024,), dtype=torch.int64, device=d) for d in devs]
    streams = [torch.npu.Stream(device=d) for d in devs]
    gam = [torch.randn((2048,), dtype=torch.bfloat16, device=d) * 0.1 for d in devs]
    for d in devs:
        torch.npu.synchronize(d)

    ar_res: Dict[int, float] = {}
    for T in BENCH_AR_TS:
        xd = [torch.randn((T, 2048), dtype=torch.bfloat16, device=d) * 0.25 for d in devs]
        rd = [torch.randn((T, 2048), dtype=torch.bfloat16, device=d) * 0.25 for d in devs]
        yd = [torch.empty_like(xd[r]) for r in range(2)]
        rod = [torch.empty_like(xd[r]) for r in range(2)]
        for d in devs:
            torch.npu.synchronize(d)
        times = [0.0, 0.0]
        bar = threading.Barrier(2)
        errs = []
        def _w_ar(r):
            try:
                torch.npu.set_device(devices[r])
                s = streams[r].npu_stream
                def _step():
                    runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                        ("t", xd[r]), ("t", rd[r]), ("t", gam[r]),
                        ("t", ar_ipc[r]), ("t", ar_ipc[1 - r]), ("t", ar_gen[r]),
                        ("f64", 1e-6), ("t", yd[r]), ("t", rod[r]),
                    ], stream_ptr=s)
                _step()
                streams[r].synchronize()
                bar.wait()
                ri = runner.capture_graph(s, _step)
                try:
                    for _ in range(warmup):
                        runner.replay_graph(ri, s)
                    streams[r].synchronize()
                    bar.wait()
                    times[r] = runner.time_stream_fn(s, lambda: runner.replay_graph(ri, s), iters)
                finally:
                    runner.destroy_graph(ri)
            except BaseException as exc:
                errs.append((r, exc))
        ts = [threading.Thread(target=_w_ar, args=(r,)) for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0][1]
        ar_res[T] = max(times)

    ag_res: Dict[Tuple[int, int], float] = {}
    for (T, C) in BENCH_AG_SHAPES:
        xd = [torch.randn((T, C), dtype=torch.bfloat16, device=d) for d in devs]
        od = [torch.empty((T, 2 * C), dtype=torch.bfloat16, device=d) for d in devs]
        for d in devs:
            torch.npu.synchronize(d)
        times = [0.0, 0.0]
        bar = threading.Barrier(2)
        errs = []
        def _w_ag(r):
            try:
                torch.npu.set_device(devices[r])
                s = streams[r].npu_stream
                def _step():
                    runner.call("aclnnXllmP2pAllgatherDim1", [
                        ("t", xd[r]), ("t", ag_ipc[r]), ("t", ag_ipc[1 - r]), ("t", ag_gen[r]),
                        ("i64", r), ("t", od[r]),
                    ], stream_ptr=s)
                _step()
                streams[r].synchronize()
                bar.wait()
                ri = runner.capture_graph(s, _step)
                try:
                    for _ in range(warmup):
                        runner.replay_graph(ri, s)
                    streams[r].synchronize()
                    bar.wait()
                    times[r] = runner.time_stream_fn(s, lambda: runner.replay_graph(ri, s), iters)
                finally:
                    runner.destroy_graph(ri)
            except BaseException as exc:
                errs.append((r, exc))
        ts = [threading.Thread(target=_w_ag, args=(r,)) for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0][1]
        ag_res[(T, C)] = max(times)
    return ar_res, ag_res


def _bench_shmem_worker(rank: int, devices: List[int], ip_port: str, opapi_path: str, shmem_path: str, warmup: int, iters: int, out_q):
    world_size = len(devices)
    n_peers = world_size - 1
    dev_id = devices[rank]
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    runner = AclnnRunner(opapi_path)
    libshmem = _init_aclshmem(shmem_path, rank, world_size, ip_port)

    ar_bytes = n_peers * AR_PEER_STRIDE_BYTES
    ag_bytes = n_peers * AG_PEER_STRIDE_BYTES
    ar_ptr = libshmem.aclshmem_malloc(ar_bytes)
    ag_ptr = libshmem.aclshmem_malloc(ag_bytes)
    runner.libacl.aclrtMemset(ctypes.c_void_p(ar_ptr), ar_bytes, 0, ar_bytes)
    runner.libacl.aclrtMemset(ctypes.c_void_p(ag_ptr), ag_bytes, 0, ag_bytes)
    libshmem.aclshmem_barrier_all()

    ar_ipc_t = runner.make_raw_tensor([ar_bytes], ACL_UINT8, ar_ptr)
    ag_ipc_t = runner.make_raw_tensor([ag_bytes], ACL_UINT8, ag_ptr)
    ar_gen = torch.zeros((512,), dtype=torch.int64, device=dev)
    ag_gen = torch.zeros((1024,), dtype=torch.int64, device=dev)
    gam = torch.randn((2048,), dtype=torch.bfloat16, device=dev) * 0.1
    cap_stream = torch.npu.Stream(device=dev)
    stream_ptr = cap_stream.npu_stream

    try:
        ar_graph, ar_eager, ag_graph, ag_eager = {}, {}, {}, {}
        for T in BENCH_AR_TS:
            x = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev) * 0.25
            res = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev) * 0.25
            y = torch.empty_like(x)
            ro = torch.empty_like(x)
            torch.npu.synchronize()
            def _step():
                runner.call("aclnnXllmP2pAllreduceAddRmsNorm", [
                    ("t", x), ("t", res), ("t", gam),
                    ("raw", ar_ipc_t), ("t", None), ("t", ar_gen),
                    ("f64", 1e-6), ("t", y), ("t", ro),
                ], stream_ptr=stream_ptr)
            for _ in range(warmup):
                _step()
            cap_stream.synchronize()
            libshmem.aclshmem_barrier_all()
            ar_eager[T] = runner.time_stream_fn(stream_ptr, _step, iters)

            ri = runner.capture_graph(stream_ptr, _step)
            try:
                for _ in range(warmup):
                    runner.replay_graph(ri, stream_ptr)
                cap_stream.synchronize()
                libshmem.aclshmem_barrier_all()
                ar_graph[T] = runner.time_stream_fn(stream_ptr, lambda: runner.replay_graph(ri, stream_ptr), iters)
            finally:
                runner.destroy_graph(ri)

        for (T, C) in BENCH_AG_SHAPES:
            x = torch.randn((T, C), dtype=torch.bfloat16, device=dev)
            out = torch.empty((T, world_size * C), dtype=torch.bfloat16, device=dev)
            torch.npu.synchronize()
            def _step():
                runner.call("aclnnXllmP2pAllgatherDim1", [
                    ("t", x), ("raw", ag_ipc_t), ("t", None), ("t", ag_gen),
                    ("i64", -world_size), ("t", out),
                ], stream_ptr=stream_ptr)
            for _ in range(warmup):
                _step()
            cap_stream.synchronize()
            libshmem.aclshmem_barrier_all()
            ag_eager[(T, C)] = runner.time_stream_fn(stream_ptr, _step, iters)

            ri = runner.capture_graph(stream_ptr, _step)
            try:
                for _ in range(warmup):
                    runner.replay_graph(ri, stream_ptr)
                cap_stream.synchronize()
                libshmem.aclshmem_barrier_all()
                ag_graph[(T, C)] = runner.time_stream_fn(stream_ptr, lambda: runner.replay_graph(ri, stream_ptr), iters)
            finally:
                runner.destroy_graph(ri)

        out_q.put((rank, ar_graph, ar_eager, ag_graph, ag_eager))
        libshmem.aclshmem_barrier_all()
    finally:
        runner.destroy_tensors([ar_ipc_t, ag_ipc_t])
        libshmem.aclshmem_free(ctypes.c_void_p(ar_ptr))
        libshmem.aclshmem_free(ctypes.c_void_p(ag_ptr))
        libshmem.aclshmem_finalize()


def _bench_hccl_worker(rank: int, devices: List[int], port: int, opapi_path: str, warmup: int, iters: int, out_q):
    world_size = len(devices)
    dev_id = devices[rank]
    torch.npu.set_device(dev_id)
    dev = torch.device(f"npu:{dev_id}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    runner = AclnnRunner(opapi_path)
    stream_ptr = torch.npu.current_stream().npu_stream
    gam = torch.randn((2048,), dtype=torch.bfloat16, device=dev) * 0.1
    try:
        ar_res, ag_res = {}, {}
        for T in BENCH_AR_TS:
            # Zero-init avoids repeated in-place all_reduce BF16 overflow to Inf/NaN
            x = torch.zeros((T, 2048), dtype=torch.bfloat16, device=dev)
            res = torch.randn((T, 2048), dtype=torch.bfloat16, device=dev) * 0.25
            y = torch.empty_like(x)
            ro = torch.empty_like(x)
            def _step():
                dist.all_reduce(x)
                # Use our own fused GammaAddRmsNorm op as the compute half of decomposed baseline
                runner.call("aclnnXllmGammaAddRmsNorm", [
                    ("t", x), ("t", res), ("t", gam), ("f64", 1e-6), ("t", y), ("t", ro),
                ], stream_ptr=stream_ptr)
            for _ in range(warmup):
                _step()
            torch.npu.synchronize()
            dist.barrier()
            ar_res[T] = runner.time_stream_fn(stream_ptr, _step, iters)

        for (T, C) in BENCH_AG_SHAPES:
            x = torch.randn((T, C), dtype=torch.bfloat16, device=dev)
            gathered = torch.empty((world_size, T, C), dtype=torch.bfloat16, device=dev)
            out = torch.empty((T, world_size * C), dtype=torch.bfloat16, device=dev)
            def _step():
                dist.all_gather_into_tensor(gathered, x)
                out.copy_(gathered.transpose(0, 1).reshape(T, world_size * C))
            for _ in range(warmup):
                _step()
            torch.npu.synchronize()
            dist.barrier()
            ag_res[(T, C)] = runner.time_stream_fn(stream_ptr, _step, iters)

        out_q.put((rank, ar_res, ag_res))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run_l4_bench(devices: List[int], port: int, opapi_path: str, shmem_path: str, warmup: int = 20, iters: int = 100):
    world_size = len(devices)
    print(f"\n[L4] Running Pure-Device Micro-Benchmark on TP{world_size} (devices={devices}, warmup={warmup}, iters={iters}) ...")

    ipc_ar, ipc_ag = {}, {}
    if world_size == 2:
        ipc_ar, ipc_ag = _bench_direct_ipc_tp2(devices, opapi_path, warmup, iters)

    ctx = torch.multiprocessing.get_context("spawn")
    q_shm = ctx.Queue()
    torch.multiprocessing.spawn(
        _bench_shmem_worker,
        args=(devices, f"tcp://127.0.0.1:{port}", opapi_path, shmem_path, warmup, iters, q_shm),
        nprocs=world_size,
        join=True,
    )
    shm_ar_g_all, shm_ar_e_all, shm_ag_g_all, shm_ag_e_all = {}, {}, {}, {}
    while not q_shm.empty():
        _, ar_g, ar_e, ag_g, ag_e = q_shm.get_nowait()
        for k, v in ar_g.items():
            shm_ar_g_all.setdefault(k, []).append(v)
        for k, v in ar_e.items():
            shm_ar_e_all.setdefault(k, []).append(v)
        for k, v in ag_g.items():
            shm_ag_g_all.setdefault(k, []).append(v)
        for k, v in ag_e.items():
            shm_ag_e_all.setdefault(k, []).append(v)
    shm_ar_g = {k: max(vs) for k, vs in shm_ar_g_all.items()}
    shm_ar_e = {k: max(vs) for k, vs in shm_ar_e_all.items()}
    shm_ag_g = {k: max(vs) for k, vs in shm_ag_g_all.items()}
    shm_ag_e = {k: max(vs) for k, vs in shm_ag_e_all.items()}

    q_hccl = ctx.Queue()
    torch.multiprocessing.spawn(
        _bench_hccl_worker,
        args=(devices, port + 100, opapi_path, warmup, iters, q_hccl),
        nprocs=world_size,
        join=True,
    )
    hccl_ar_all, hccl_ag_all = {}, {}
    while not q_hccl.empty():
        _, ar_m, ag_m = q_hccl.get_nowait()
        for k, v in ar_m.items():
            hccl_ar_all.setdefault(k, []).append(v)
        for k, v in ag_m.items():
            hccl_ag_all.setdefault(k, []).append(v)
    hccl_ar = {k: max(vs) for k, vs in hccl_ar_all.items()}
    hccl_ag = {k: max(vs) for k, vs in hccl_ag_all.items()}

    print(f"\n=== TP{world_size} AllreduceAddRmsNorm (H=2048, avg us over {iters} iters) ===")
    if world_size == 2:
        print(f"{'T':>6} | {'Key1 Graph':>12} | {'Key2 Graph':>12} | {'Key2 Eager':>12} | {'HCCL+Norm':>12} | {'Graph vs HCCL':>14}")
        print("-" * 82)
        for T in BENCH_AR_TS:
            sp = hccl_ar[T] / shm_ar_g[T]
            print(f"{T:>6} | {ipc_ar[T]:>9.2f} us | {shm_ar_g[T]:>9.2f} us | {shm_ar_e[T]:>9.2f} us | {hccl_ar[T]:>9.2f} us | {sp:>13.2f}x")
    else:
        print(f"{'T':>6} | {'Key2 Graph':>12} | {'Key2 Eager':>12} | {'HCCL+Norm':>12} | {'Graph vs HCCL':>14}")
        print("-" * 68)
        for T in BENCH_AR_TS:
            sp = hccl_ar[T] / shm_ar_g[T]
            print(f"{T:>6} | {shm_ar_g[T]:>9.2f} us | {shm_ar_e[T]:>9.2f} us | {hccl_ar[T]:>9.2f} us | {sp:>13.2f}x")

    print(f"\n=== TP{world_size} AllgatherDim1 (avg us over {iters} iters) ===")
    if world_size == 2:
        print(f"{'(T, C)':>12} | {'Key1 Graph':>12} | {'Key2 Graph':>12} | {'Key2 Eager':>12} | {'HCCL+Perm':>12} | {'Graph vs HCCL':>14}")
        print("-" * 88)
        for sc in BENCH_AG_SHAPES:
            sp = hccl_ag[sc] / shm_ag_g[sc]
            print(f"{str(sc):>12} | {ipc_ag[sc]:>9.2f} us | {shm_ag_g[sc]:>9.2f} us | {shm_ag_e[sc]:>9.2f} us | {hccl_ag[sc]:>9.2f} us | {sp:>13.2f}x")
    else:
        print(f"{'(T, C)':>12} | {'Key2 Graph':>12} | {'Key2 Eager':>12} | {'HCCL+Perm':>12} | {'Graph vs HCCL':>14}")
        print("-" * 74)
        for sc in BENCH_AG_SHAPES:
            sp = hccl_ag[sc] / shm_ag_g[sc]
            print(f"{str(sc):>12} | {shm_ag_g[sc]:>9.2f} us | {shm_ag_e[sc]:>9.2f} us | {hccl_ag[sc]:>9.2f} us | {sp:>13.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("host", "ipc", "multi", "bench", "all"), default="host")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--devices", type=str, default="0,1")
    parser.add_argument("--port", type=int, default=29700)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    opapi_path = _find_opapi_so()
    print(f"Using libcust_opapi.so: {opapi_path}")
    devices = [int(x) for x in args.devices.split(",") if x.strip()]

    if args.mode in ("host", "all"):
        run_l1_host_contracts(args.device if args.mode == "host" else devices[0], opapi_path)
    if args.mode in ("ipc", "all"):
        run_l2_l3_direct_ipc_tp2(devices[:2], opapi_path)
    if args.mode in ("multi", "all"):
        shmem_path = _find_shmem_so()
        assert shmem_path, "Cannot locate libshmem.so; set XLLM_SHMEM_SO"
        print(f"Using libshmem.so: {shmem_path}")
        run_l2_l3_aclshmem(devices, args.port, opapi_path, shmem_path)
    if args.mode == "bench":
        shmem_path = _find_shmem_so()
        assert shmem_path, "Cannot locate libshmem.so; set XLLM_SHMEM_SO"
        print(f"Using libshmem.so: {shmem_path}")
        run_l4_bench(devices, args.port, opapi_path, shmem_path, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
