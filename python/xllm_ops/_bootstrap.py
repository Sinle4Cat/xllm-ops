"""Lightweight stdlib-only OPP environment bootstrap for xllm_ops."""
from __future__ import annotations

import os
from pathlib import Path

_VENDOR_NAME = "custom_xllm_gdn_xllm_math"


def get_opp_vendor_dir() -> Path:
    return Path(__file__).resolve().parent / "opp" / "vendors" / _VENDOR_NAME


def get_opapi_lib_path() -> Path:
    return get_opp_vendor_dir() / "op_api" / "lib" / "libcust_opapi.so"


def bootstrap_opp_env() -> Path | None:
    """Prepend bundled custom OPP path before CANN / torch_npu initializes."""
    vendor_dir = get_opp_vendor_dir()
    if not vendor_dir.is_dir():
        return None
    vendor_str = str(vendor_dir)
    current = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if vendor_str not in parts:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([vendor_str, *parts])
    return vendor_dir


bootstrap_opp_env()
