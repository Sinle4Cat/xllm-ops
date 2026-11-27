/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef ACLNN_SHARED_EXPERT_MATMUL_NZ_H
#define ACLNN_SHARED_EXPERT_MATMUL_NZ_H

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus
aclnnSharedExpertMatmulNzGetWorkspaceSize(const aclTensor* x,
                                          const aclTensor* gateUp,
                                          const aclTensor* scalar,
                                          const aclTensor* gateUpOut,
                                          const aclTensor* scalarOut,
                                          uint64_t* workspaceSize,
                                          aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnSharedExpertMatmulNz(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
