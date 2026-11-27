/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include <cstdint>

namespace matmul_nz_decode {

constexpr int64_t kM = 16;
constexpr int64_t kFractal = 16;

inline bool supported_shape(int64_t k, int64_t n) {
  return (k == 256 && n == 2048) ||
         (k == 2048 && (n == 1 || n == 32 || n == 256 || n == 2048 ||
                       n == 4608 || n == 6144));
}

}  // namespace matmul_nz_decode
