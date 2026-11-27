#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software under the CANN Open Software License Agreement Version 2.0.
"""Benchmark BF16 paged decode with explicit synthetic cache metadata."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path

import torch
import torch_npu


QUERY_SHAPE = (16, 8, 256)
CACHE_SHAPE = (3744, 128, 256)
TABLE_SHAPE = (16, 2049)
PAGE_SIZE = 128


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--expected-device", help="Require this substring in the runtime device name")
    parser.add_argument("--lengths", default="29952", help="One KV length or 16 comma-separated lengths")
    parser.add_argument("--cache-pages", type=int, default=CACHE_SHAPE[0])
    parser.add_argument("--table-width", type=int, default=TABLE_SHAPE[1])
    parser.add_argument("--scale", type=float, default=1 / math.sqrt(256))
    parser.add_argument("--inner-precise", type=int, default=0)
    parser.add_argument("--lse", action="store_true")
    parser.add_argument("--mapping", choices=("shuffled", "sequential"), default="shuffled")
    parser.add_argument("--share-group", type=int, choices=(1, 4, 8, 16), default=1,
                        help="Share physical KV pages within each consecutive group of sequences")
    parser.add_argument("--shared-prefix-pages", type=int,
                        help="Share only this many leading pages and give every sequence its own suffix")
    parser.add_argument("--change-shared-page", nargs="?", const=1, type=int,
                        choices=range(1, TABLE_SHAPE[0]), metavar="SEQUENCE",
                        help="Change a middle active page in this zero-based sequence (default: 1)")
    parser.add_argument("--distinct-padding", action="store_true",
                        help="Put a different valid page ID after the active pages in each table row")
    parser.add_argument("--allow-page-reuse", action="store_true", help="Allow exploratory cases beyond cache capacity")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--kv-buffers", type=int, choices=(1, 4), default=1,
                        help="Rotate identical KV data across separate device allocations")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    measurement = parser.add_mutually_exclusive_group()
    measurement.add_argument("--profile", action="store_true", help="Use only the marked profiling loop")
    measurement.add_argument("--external-profile", action="store_true", help="Run a plain loop for msprof collection")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.cache_pages, args.table_width) < 1:
        parser.error("Cache pages and table width must be positive")
    lengths = [int(value) for value in args.lengths.split(",")]
    if len(lengths) == 1:
        lengths *= TABLE_SHAPE[0]
    if len(lengths) != TABLE_SHAPE[0]:
        parser.error("Provide one KV length or exactly 16 lengths")
    max_length = args.table_width * PAGE_SIZE
    if any(length < 1 or length > max_length for length in lengths):
        parser.error(f"KV lengths must be in [1, {max_length}]")
    page_counts = [(length + PAGE_SIZE - 1) // PAGE_SIZE for length in lengths]
    required_pages = sum(max(page_counts[start:start + args.share_group])
                         for start in range(0, TABLE_SHAPE[0], args.share_group))
    if args.shared_prefix_pages is not None:
        prefix = args.shared_prefix_pages
        if not 1 <= prefix <= min(page_counts) or args.share_group == 1 or args.change_shared_page:
            parser.error("Use a valid shared prefix with group 4, 8 or 16 and no single-page mutation")
        required_pages = sum(page_counts) - prefix * (TABLE_SHAPE[0] - TABLE_SHAPE[0] // args.share_group)
    if args.change_shared_page and (args.share_group == 1 or required_pages >= args.cache_pages):
        parser.error("Changing a shared page requires shared groups and one spare physical page")
    args.wrap_page_ids = required_pages > args.cache_pages
    if args.wrap_page_ids and not args.allow_page_reuse:
        parser.error(f"KV lengths exceed {args.cache_pages} physical pages; use --allow-page-reuse for exploratory cases")
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error("Warmup, iterations and rounds must be positive")
    args.lengths = lengths
    args.page_counts = page_counts
    return args


def inputs(args):
    generator = torch.Generator().manual_seed(args.seed)
    query = torch.empty(QUERY_SHAPE, dtype=torch.bfloat16).normal_(generator=generator)
    cache_shape = (args.cache_pages, *CACHE_SHAPE[1:])
    key = torch.empty(cache_shape, dtype=torch.bfloat16).normal_(generator=generator)
    value = torch.empty(cache_shape, dtype=torch.bfloat16).normal_(generator=generator)
    table = torch.full((TABLE_SHAPE[0], args.table_width), -1, dtype=torch.int32)
    page_ids = torch.arange(args.cache_pages, dtype=torch.int32)
    if args.mapping == "shuffled":
        page_ids = page_ids[torch.randperm(args.cache_pages, generator=generator)]
    offset = 0
    for start in range(0, TABLE_SHAPE[0], args.share_group):
        counts = args.page_counts[start:start + args.share_group]
        group_pages = max(counts) if args.shared_prefix_pages is None else args.shared_prefix_pages
        indices = (torch.arange(group_pages) + offset) % args.cache_pages
        pages = page_ids[indices]
        offset += group_pages
        for batch, count in enumerate(counts, start=start):
            shared = min(count, group_pages)
            table[batch, :shared] = pages[:shared]
            if shared < count:
                suffix = count - shared
                indices = (torch.arange(suffix) + offset) % args.cache_pages
                table[batch, shared:count] = page_ids[indices]
                offset += suffix
            if args.distinct_padding and count < args.table_width:
                table[batch, count] = batch % args.cache_pages
    if args.change_shared_page:
        batch = args.change_shared_page
        spare = int(page_ids[offset])
        table[batch, args.page_counts[batch] // 2] = spare
        value[spare].fill_(32)
    return query, key, value, table


def reference(cpu_inputs, args):
    query, key, value, table = cpu_inputs
    output = torch.empty(QUERY_SHAPE, dtype=torch.float32)
    lse = torch.empty((16, 8, 1), dtype=torch.float32)
    for batch, length in enumerate(args.lengths):
        count = (length + PAGE_SIZE - 1) // PAGE_SIZE
        pages = table[batch, :count].long()
        k = key[pages].reshape(-1, 256)[:length].float()
        v = value[pages].reshape(-1, 256)[:length].float()
        scores = torch.matmul(query[batch].float(), k.t()) * args.scale
        output[batch] = torch.matmul(torch.softmax(scores, dim=-1), v)
        lse[batch, :, 0] = torch.logsumexp(scores, dim=-1)
    return output, lse


def check(actual, expected):
    dtype = actual.dtype
    rtol, atol, max_abs_limit = (2 ** -10, 2 ** -16, 1e-2) if dtype == torch.float32 else (2 ** -6, 2 ** -6, 1.0)
    actual = actual.detach().cpu().float()
    expected = expected.reshape(actual.shape)
    error = (actual - expected).abs()
    matches = error <= (atol + rtol * expected.abs())
    finite = bool(torch.isfinite(actual).all())
    matched_ratio = float(matches.float().mean())
    max_abs_error = float(error.max())
    return {
        "pass": finite and matched_ratio >= 0.99 and max_abs_error <= max_abs_limit,
        "dtype": str(dtype),
        "finite": finite,
        "matched_ratio": matched_ratio,
        "max_abs_error": max_abs_error,
        "rms_error": float(error.square().mean().sqrt()),
        "output_sha256": hashlib.sha256(actual.contiguous().numpy().tobytes()).hexdigest(),
        "rtol": rtol,
        "atol": atol,
        "max_abs_error_limit": max_abs_limit,
    }


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[4], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def installed_binaries():
    hashes = {}
    for root in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(":"):
        if not root:
            continue
        kernel_dir = Path(root) / "op_impl/ai_core/tbe/kernel"
        for binary in sorted(kernel_dir.glob("*/fused_infer_attention_score/FusedInferAttentionScore_*.o")):
            hashes[str(binary)] = hashlib.sha256(binary.read_bytes()).hexdigest()
    return hashes


def main():
    args = arguments()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    if args.expected_device and args.expected_device.casefold() not in device_name.casefold():
        raise RuntimeError(f"Expected device containing {args.expected_device!r}, found {device_name!r}")
    cpu_inputs = inputs(args)
    q, k, v, table = [tensor.npu() for tensor in cpu_inputs]
    kv_buffers = [(k, v)]
    for _ in range(args.kv_buffers - 1):
        kv_buffers.append((k.clone(), v.clone()))
    kv_buffer_index = 0
    metadata = {
        "query_shape": QUERY_SHAPE,
        "key_shape": tuple(cpu_inputs[1].shape),
        "value_shape": tuple(cpu_inputs[2].shape),
        "table_shape": tuple(cpu_inputs[3].shape),
        "shared_page_group_size": args.share_group,
        "shared_prefix_pages": args.shared_prefix_pages,
        "changed_shared_page": args.change_shared_page is not None,
        "changed_shared_page_sequence": args.change_shared_page,
        "distinct_page_padding": args.distinct_padding,
        "unique_active_pages": len(torch.unique(torch.cat([
            cpu_inputs[3][batch, :count] for batch, count in enumerate(args.page_counts)
        ]))),
        "dtype": "bfloat16",
        "input_layout": "TND",
        "num_heads": 8,
        "num_key_value_heads": 1,
        "block_size": PAGE_SIZE,
        "actual_seq_lengths": list(range(1, 17)),
        "actual_seq_lengths_kv": args.lengths,
        "scale": args.scale,
        "sparse_mode": 0,
        "inner_precise": args.inner_precise,
        "softmax_lse_flag": args.lse,
        "mapping": args.mapping,
        "kv_buffers": args.kv_buffers,
        "logical_pages": sum((length + PAGE_SIZE - 1) // PAGE_SIZE for length in args.lengths),
        "physical_page_reuse": args.wrap_page_ids,
        "seed": args.seed,
        "synthetic": True,
    }

    def invoke():
        nonlocal kv_buffer_index
        key, value = kv_buffers[kv_buffer_index]
        kv_buffer_index = (kv_buffer_index + 1) % args.kv_buffers
        return torch_npu.npu_fused_infer_attention_score(
            q, key, value, block_table=table,
            actual_seq_lengths=metadata["actual_seq_lengths"],
            actual_seq_lengths_kv=args.lengths,
            num_heads=8, num_key_value_heads=1, input_layout="TND",
            block_size=PAGE_SIZE, scale=args.scale,
            inner_precise=args.inner_precise, softmax_lse_flag=args.lse,
        )

    output, lse = invoke()
    torch.npu.synchronize()
    result = {
        "metadata": metadata,
        "environment": {
            "revision": revision(),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "device": device_name,
            "expected_device": args.expected_device,
            "host": platform.node(),
            "ascend_home_path": os.getenv("ASCEND_HOME_PATH"),
            "ascend_custom_opp_path": os.getenv("ASCEND_CUSTOM_OPP_PATH"),
            "installed_fia_binaries_sha256": installed_binaries(),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "pid": os.getpid(),
            "loaded_operator_libraries": sorted({
                line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if any(name in line for name in ("libcust_op", "liboptiling", "libopapi_transformer"))
            }),
            "workspace_source_sha256": {
                name: hashlib.sha256((Path(__file__).resolve().parents[2] / name).read_bytes()).hexdigest()
                for name in (
                    "op_host/fused_infer_attention_score_tiling.cpp",
                    "op_kernel/arch22/flash_attention_regular.h",
                    "op_kernel/arch22/attn_infra/epilogue/block/CombineScale.hpp",
                    "op_kernel/arch22/attn_infra/epilogue/block/fused_block_epilogue_rescale_o.hpp",
                    "op_kernel/arch22/attn_infra/gemm/block/fused_block_mmad_pv.hpp",
                )
            },
        },
    }
    if not args.skip_reference:
        golden, golden_lse = reference(cpu_inputs, args)
        result["precision"] = check(output, golden)
        if args.lse:
            result["lse_precision"] = check(lse, golden_lse)
        if not result["precision"]["pass"] or not result.get("lse_precision", {"pass": True})["pass"]:
            print(json.dumps(result, indent=2), flush=True)
            raise RuntimeError("Reference comparison failed")
    for _ in range(args.warmup):
        invoke()
    torch.npu.synchronize()
    if args.external_profile:
        for _ in range(args.iterations):
            invoke()
        torch.npu.synchronize()
        result["external_profile"] = {
            "warmup_calls": args.warmup,
            "validation_calls": 1,
            "measurement_calls": args.iterations,
        }
    elif args.profile:
        from torch.profiler import record_function
        from torch_npu.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
            with record_function("fia_fixed_shape"):
                for _ in range(args.iterations):
                    invoke()
                torch.npu.synchronize()
        if args.output:
            trace_path = args.output.with_suffix(".trace.json")
            prof.export_chrome_trace(str(trace_path))
            trace = json.loads(trace_path.read_text())
            events = trace if isinstance(trace, list) else trace["traceEvents"]
            kernels = [
                event for event in events
                if "FusedInferAttentionScore" in event.get("name", "")
                and "KERNEL" in event.get("args", {}).get("Task Type", "")
                and "dur" in event
            ]
            durations = [float(event["dur"]) for event in kernels]
            if not durations:
                raise RuntimeError("No FIA device kernels found in the profiling trace")
            result["kernel_us"] = {
                "median": statistics.median(durations),
                "mean": statistics.mean(durations),
                "min": min(durations),
                "max": max(durations),
                "samples": durations,
                "names": sorted({event["name"] for event in kernels}),
            }
    else:
        samples = []
        for _ in range(args.rounds):
            starts = [torch.npu.Event(enable_timing=True) for _ in range(args.iterations)]
            ends = [torch.npu.Event(enable_timing=True) for _ in range(args.iterations)]
            for start, end in zip(starts, ends):
                start.record()
                invoke()
                end.record()
            torch.npu.synchronize()
            samples.extend(start.elapsed_time(end) * 1000 for start, end in zip(starts, ends))
        result["event_us"] = {
            "median": statistics.median(samples),
            "mean": statistics.mean(samples),
            "min": min(samples),
            "max": max(samples),
            "samples": samples,
        }
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
