/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "kernel_operator.h"
#include "matmul_nz_decode_compact.h"
#include "matmul_nz_decode_full_leaf.h"
#include "matmul_nz_decode_wide.h"

extern "C" __global__ __aicore__ void matmul_nz_decode(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  GET_TILING_DATA(data, tiling);
  if (TILING_KEY_IS(0)) {
    matmul_nz_decode_compact::Compute<256, 128, 64>(
        x, weight, y, data.n, data.active_cores);
  } else if (TILING_KEY_IS(1)) {
    matmul_nz_decode_full_leaf::Compute(
        x, weight, y, data.n, data.active_cores);
  } else if (TILING_KEY_IS(2)) {
    matmul_nz_decode_wide::Compute<128, 64, 256, 2, true>(
        x, weight, y, data.n, data.active_cores);
  } else if (TILING_KEY_IS(3)) {
    matmul_nz_decode_wide::Compute<256, 64, 256, 3, true>(
        x, weight, y, data.n, data.active_cores);
  } else if (TILING_KEY_IS(4)) {
    matmul_nz_decode_full_leaf::Compute<false, true>(x, weight, y, 1, 1);
  }
}
