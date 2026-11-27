# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        xllm_split_qkv_rmsnorm_mrope_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME XllmSplitQkvRmsnormMrope
    OPTIONS
        -Wno-deprecated-declarations
        -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xllm_split_qkv_rmsnorm_mrope ACLNNTYPE aclnn)
endif()
