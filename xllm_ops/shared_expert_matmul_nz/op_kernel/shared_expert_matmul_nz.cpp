/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "shared_expert_matmul_nz_kernel.h"

extern "C" __global__ __aicore__ void shared_expert_matmul_nz(
    GM_ADDR x,
    GM_ADDR gate_up,
    GM_ADDR scalar,
    GM_ADDR gate_up_out,
    GM_ADDR scalar_out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  GET_TILING_DATA(tiling_data, tiling);
  const uint32_t panel_cores = tiling_data.panel_cores;
  if (AscendC::GetBlockIdx() == panel_cores) {
    shared_expert_matmul_nz_detail::ComputeScalar(
        x, scalar, scalar_out, panel_cores);
  } else {
    shared_expert_matmul_nz_detail::ComputeGateUp(
        x, gate_up, gate_up_out, panel_cores);
  }
}
