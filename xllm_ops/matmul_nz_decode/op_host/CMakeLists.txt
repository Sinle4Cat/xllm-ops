# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE matmul_nz_decode_def.cpp)
endif()

add_ops_tiling_keys(
    OP_NAME MatmulNzDecode
    TILING_KEYS 0 1 2 3 4
)

# The production kernels explicitly order MTE2, MTE1, M and FIX events.
add_ops_compile_options(
    OP_NAME MatmulNzDecode
    OPTIONS --cce-auto-sync=off
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE matmul_nz_decode ACLNNTYPE aclnn_inner)
endif()
