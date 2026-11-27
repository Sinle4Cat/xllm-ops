/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// 独立 ACLNN 示例；先构建并安装 matmul_nz_decode、shared_expert_matmul_nz。
// 令 ASCEND_CUSTOM_OPP_PATH 指向私有安装目录中的 vendors/custom_xllm_math：
// g++ -O2 -std=c++17 matmul_nz_decode_test.cpp -o decode_nz_test \
//   -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_CUSTOM_OPP_PATH/op_api/include" \
//   -L"$ASCEND_HOME_PATH/lib64" -L"$ASCEND_CUSTOM_OPP_PATH/op_api/lib" \
//   -lcust_opapi -lnnopbase -lascendcl
// LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH" ./decode_nz_test 0
// 目标设备：Ascend910_9382、CANN 9.1；参数是当前可见设备编号。

#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aclnnop/aclnn_matmul_nz_decode.h"
#include "aclnnop/aclnn_shared_expert_matmul_nz.h"

namespace {

void Check(int rc, const char* operation) {
  if (rc != 0) {
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(rc));
  }
}

uint16_t Bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffU + ((bits >> 16U) & 1U);
  return static_cast<uint16_t>(bits >> 16U);
}

float Float(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16U;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

struct Tensor {
  aclTensor* desc = nullptr;
  void* data = nullptr;
  size_t elements;

  Tensor(const std::vector<int64_t>& logical,
         const std::vector<int64_t>& storage,
         aclFormat format) {
    std::vector<int64_t> strides(logical.size(), 1);
    for (size_t i = logical.size() - 1; i > 0; --i) {
      strides[i - 1] = strides[i] * logical[i];
    }
    elements = 1;
    for (auto d : storage) elements *= d;
    Check(aclrtMalloc(&data, elements * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    desc = aclCreateTensor(logical.data(), logical.size(), ACL_BF16, strides.data(), 0,
                           format, storage.data(), storage.size(), data);
    if (desc == nullptr) {
      aclrtFree(data);
      data = nullptr;
      throw std::runtime_error("aclCreateTensor returned nullptr");
    }
  }

  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  ~Tensor() {
    if (desc != nullptr) aclDestroyTensor(desc);
    if (data != nullptr) aclrtFree(data);
  }

  void Write(const std::vector<uint16_t>& host) {
    if (host.size() != elements) throw std::runtime_error("host storage size mismatch");
    Check(aclrtMemcpy(data, elements * 2, host.data(), host.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
  }

  std::vector<uint16_t> Read() const {
    std::vector<uint16_t> host(elements);
    Check(aclrtMemcpy(host.data(), host.size() * 2, data, elements * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H");
    return host;
  }
};

// B 的逻辑维度是 [K,N]；仅物理存储为 [ceil(N/16),K/16,16,16]。
std::vector<uint16_t> PackNz(const std::vector<uint16_t>& b, int64_t k, int64_t n) {
  std::vector<uint16_t> packed(((n + 15) / 16) * (k / 16) * 256, Bf16(0));
  for (int64_t i = 0; i < k; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      const int64_t offset = (((j / 16) * (k / 16) + i / 16) * 16 + i % 16) * 16 + j % 16;
      packed[offset] = b[i * n + j];
    }
  }
  return packed;
}

std::vector<uint16_t> Values(int64_t rows, int64_t cols, int seed) {
  std::vector<uint16_t> result(rows * cols);
  uint32_t state = static_cast<uint32_t>(seed);
  for (auto& value : result) {
    state = state * 1664525U + 1013904223U;
    value = Bf16((static_cast<int>((state >> 16U) % 17U) - 8) / 16.0F);
  }
  return result;
}

void Compare(const Tensor& output,
             const std::vector<uint16_t>& x,
             const std::vector<uint16_t>& b,
             int64_t k,
             int64_t n) {
  const auto got = output.Read();
  size_t mismatches = 0;
  for (int64_t m = 0; m < 16; ++m) {
    for (int64_t col = 0; col < n; ++col) {
      double sum = 0;
      for (int64_t row = 0; row < k; ++row) {
        sum += static_cast<double>(Float(x[m * k + row])) * Float(b[row * n + col]);
      }
      if (got[m * n + col] != Bf16(static_cast<float>(sum))) ++mismatches;
    }
  }
  if (mismatches != 0) {
    throw std::runtime_error("CPU BF16 reference mismatch: " + std::to_string(mismatches));
  }
}

template <typename Launch>
void Run(uint64_t bytes, aclOpExecutor* executor, aclrtStream stream, Launch launch) {
  void* workspace = nullptr;
  if (bytes > 0) Check(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace malloc");
  const auto status = launch(workspace, bytes, executor, stream);
  const auto sync = aclrtSynchronizeStream(stream);
  if (workspace != nullptr) aclrtFree(workspace);
  Check(status, "ACLNN execution");
  Check(sync, "ACLNN synchronization");
}

void Single(int64_t k, int64_t n, aclrtStream stream) {
  Tensor x({16, k}, {16, k}, ACL_FORMAT_ND);
  Tensor b({k, n}, {(n + 15) / 16, k / 16, 16, 16}, ACL_FORMAT_FRACTAL_NZ);
  Tensor y({16, n}, {16, n}, ACL_FORMAT_ND);
  const auto hx = Values(16, k, 101);
  const auto hb = Values(k, n, 202);
  x.Write(hx);
  b.Write(PackNz(hb, k, n));
  y.Write(std::vector<uint16_t>(16 * n, 0x7fc0));  // NaN 哨兵检查完整写出。
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  Check(aclnnMatmulNzDecodeGetWorkspaceSize(x.desc, b.desc, y.desc, &size, &executor), "single query");
  Run(size, executor, stream, aclnnMatmulNzDecode);
  Compare(y, hx, hb, k, n);
  std::cout << "single [16," << k << "] @ [" << k << ',' << n << "] PASS\n";
}

void Shared(aclrtStream stream) {
  constexpr int64_t k = 2048;
  Tensor x({16, k}, {16, k}, ACL_FORMAT_ND);
  Tensor b0({k, 512}, {32, 128, 16, 16}, ACL_FORMAT_FRACTAL_NZ);
  Tensor b1({k, 1}, {1, 128, 16, 16}, ACL_FORMAT_FRACTAL_NZ);
  Tensor y0({16, 512}, {16, 512}, ACL_FORMAT_ND);
  Tensor y1({16, 1}, {16, 1}, ACL_FORMAT_ND);
  const auto hx = Values(16, k, 303);
  const auto hb0 = Values(k, 512, 404);
  const auto hb1 = Values(k, 1, 505);
  x.Write(hx);
  b0.Write(PackNz(hb0, k, 512));
  b1.Write(PackNz(hb1, k, 1));
  y0.Write(std::vector<uint16_t>(16 * 512, 0x7fc0));
  y1.Write(std::vector<uint16_t>(16, 0x7fc0));
  uint64_t size = 0;
  aclOpExecutor* executor = nullptr;
  Check(aclnnSharedExpertMatmulNzGetWorkspaceSize(x.desc, b0.desc, b1.desc, y0.desc, y1.desc, &size, &executor), "shared query");
  Run(size, executor, stream, aclnnSharedExpertMatmulNz);
  Compare(y0, hx, hb0, k, 512);
  Compare(y1, hx, hb1, k, 1);
  std::cout << "shared [16,512] + [16,1] PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::stoi(argv[1]) : 0;
  aclrtStream stream = nullptr;
  try {
    Check(aclInit(nullptr), "aclInit");
    Check(aclrtSetDevice(device), "aclrtSetDevice");
    Check(aclrtCreateStream(&stream), "aclrtCreateStream");
    const std::array<std::pair<int64_t, int64_t>, 7> shapes = {{{256, 2048}, {2048, 32}, {2048, 256},
        {2048, 2048}, {2048, 4608}, {2048, 6144}, {2048, 1}}};
    for (const auto& shape : shapes) Single(shape.first, shape.second, stream);
    Shared(stream);
    Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
    stream = nullptr;
    Check(aclrtResetDevice(device), "aclrtResetDevice");
    Check(aclFinalize(), "aclFinalize");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    if (stream != nullptr) aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return 1;
  }
}
