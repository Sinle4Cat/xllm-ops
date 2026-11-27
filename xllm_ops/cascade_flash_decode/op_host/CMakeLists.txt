# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        cascade_flash_decode_def.cpp
    )
endif()

add_ops_tiling_keys(
    OP_NAME CascadeFlashDecode
    TILING_KEYS 1 2
)

add_ops_compile_options(
    OP_NAME CascadeFlashDecode
    OPTIONS
        -Wno-deprecated-declarations
        -Wno-error
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE cascade_flash_decode ACLNNTYPE aclnn)
endif()
