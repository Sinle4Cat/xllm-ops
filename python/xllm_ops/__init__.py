"""xllm_ops: High-performance Ascend Mega GDN decode/prefill custom operators."""
from __future__ import annotations

from ._bootstrap import bootstrap_opp_env, get_opapi_lib_path, get_opp_vendor_dir
from .gdn import (
    CALLS,
    MODE,
    get_neg_one_i32,
    get_stats,
    initialize,
    is_available,
    mega_gdn_paged_decode,
    mega_gdn_paged_prefill,
    prepare_device,
    reset_stats,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CALLS",
    "MODE",
    "bootstrap_opp_env",
    "get_opp_vendor_dir",
    "get_opapi_lib_path",
    "get_neg_one_i32",
    "get_stats",
    "initialize",
    "is_available",
    "mega_gdn_paged_decode",
    "mega_gdn_paged_prefill",
    "prepare_device",
    "reset_stats",
]
