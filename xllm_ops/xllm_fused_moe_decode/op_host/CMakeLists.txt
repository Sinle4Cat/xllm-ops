# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        xllm_fused_moe_decode_def.cpp
    )
endif()

add_ops_tiling_keys(
    OP_NAME XllmFusedMoeDecode
    TILING_KEYS 1 2 3 4
)

add_ops_compile_options(
    OP_NAME XllmFusedMoeDecode
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xllm_fused_moe_decode ACLNNTYPE aclnn)
endif()
