# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        xllm_p2p_allreduce_add_rms_norm_def.cpp
    )
endif()

string(TOLOWER "${SOC_VERSION}" _P2P_AR_SOC_LOWER)
string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _P2P_AR_UNIT_LOWER)
if(_P2P_AR_SOC_LOWER MATCHES "ascend950" OR _P2P_AR_UNIT_LOWER MATCHES "ascend950")
    set(_P2P_AR_CATLASS_ARCH "-DCATLASS_ARCH=3510")
else()
    set(_P2P_AR_CATLASS_ARCH "-DCATLASS_ARCH=2201")
endif()

# TilingKey 1: Direct-IPC 2-rank; TilingKey 2: CATCCOS + ACLSHMEM multi-rank
add_ops_tiling_keys(
    OP_NAME XllmP2pAllreduceAddRmsNorm
    TILING_KEYS 1 2
)

add_ops_compile_options(
    OP_NAME XllmP2pAllreduceAddRmsNorm
    OPTIONS
        ${_P2P_AR_CATLASS_ARCH}
        -Wno-deprecated-declarations
        -Wno-ignored-attributes
        -Wno-macro-redefined
        -Wno-error
        -I${ASCEND_CANN_PACKAGE_PATH}/include
        -I${OPS_ADV_UTILS_KERNEL_INC}
        -I${CMAKE_SOURCE_DIR}/../third_party/catlass/include
        -I${CMAKE_SOURCE_DIR}/../third_party/catccos/include
        -I${CMAKE_SOURCE_DIR}/../third_party/shmem/include
        -I${CMAKE_SOURCE_DIR}/../third_party/shmem/src
        -I${CMAKE_SOURCE_DIR}/../third_party/shmem/src/device
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE xllm_p2p_allreduce_add_rms_norm ACLNNTYPE aclnn)
endif()
