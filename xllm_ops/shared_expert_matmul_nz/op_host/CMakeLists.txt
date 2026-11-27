# Copyright 2026 The xLLM Authors. All Rights Reserved.

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE shared_expert_matmul_nz_def.cpp)
endif()

add_ops_tiling_keys(
    OP_NAME SharedExpertMatmulNz
    TILING_KEYS 0
)

add_ops_compile_options(
    OP_NAME SharedExpertMatmulNz
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Wno-error
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE shared_expert_matmul_nz ACLNNTYPE aclnn_inner)
endif()
