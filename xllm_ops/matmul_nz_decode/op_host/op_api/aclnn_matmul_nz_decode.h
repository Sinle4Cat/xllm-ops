/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus
aclnnMatmulNzDecodeGetWorkspaceSize(const aclTensor* x,
                                   const aclTensor* weight,
                                   const aclTensor* y,
                                   uint64_t* workspaceSize,
                                   aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus
aclnnMatmulNzDecode(void* workspace,
                    uint64_t workspaceSize,
                    aclOpExecutor* executor,
                    aclrtStream stream);

#ifdef __cplusplus
}
#endif
