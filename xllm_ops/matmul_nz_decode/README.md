# MatmulNzDecode

BF16 解码投影，计算 `y = x @ weight`。固定 `M=16`，输入激活和输出均为连续 ND，权重为真正二维 `FRACTAL_NZ` 张量。

| 输入/输出 | dtype | 逻辑 shape | 物理 shape |
| --- | --- | --- | --- |
| x | BF16 | `[16,K]` | `[16,K]` |
| weight | BF16 | `[K,N]` | `[ceil(N/16),K/16,16,16]`，轴序 `[N1,K1,K0,N0]` |
| y | BF16 | `[16,N]` | `[16,N]` |

| K | N | 生产实现 |
| --- | --- | --- |
| 256 | 2048 | 整 K 驻留，N 面板均分，K64 累加 |
| 2048 | 32、256 | 每核每波 N16，单次 K2048 矩乘 |
| 2048 | 2048 | N128/K64，K256 搬运，双缓冲权重，权重绕过 L2 |
| 2048 | 4608、6144 | N256/K64，K256 搬运，三缓冲权重，权重绕过 L2 |
| 2048 | 1 | 一个 AIC，单次 K2048 矩乘，直接输出 `[16,1]` |

OPP 注册 `ascend910_93`，tiling 通过平台 `SoC_version` 精确限定 `Ascend910_9382`，并根据实际 AIC 数与 N 分块数取较小值。其他 dtype、格式、M、K/N 组合、NZ 物理轴或芯片平台均在推理或 tiling 阶段拒绝。

## ACLNN 调用

构建并安装本仓 OPP 后，使用 `aclnnop/aclnn_matmul_nz_decode.h` 中的两阶段接口：

```cpp
#include "aclnnop/aclnn_matmul_nz_decode.h"

aclnnMatmulNzDecodeGetWorkspaceSize(x, weight, y, &workspaceSize, &executor);
aclnnMatmulNzDecode(workspace, workspaceSize, executor, stream);
```

完整的[单输出 C++ 示例](../../test/cpp_test/matmul_nz_decode_test.cpp)可直接编译运行。

按 `GetWorkspaceSize` 返回的大小分配 workspace，再调用执行接口。内核中间结果驻留片上，workspace 仅包含 CANN 系统预留区域。

权重描述符的逻辑 shape 为 `[K,N]`、逻辑 stride 为 `[N,1]`，`storageFormat=ACL_FORMAT_FRACTAL_NZ`，`storageShape=[ceil(N/16),K/16,16,16]`。调用方在图捕获前通过标准格式转换准备权重；原模型若保存 `W[N,K]`，先将 ND 权重转置为连续的 `B[K,N]`，再转换 NZ。N=1 保持逻辑 `[2048,1]`，物理存储完整的 `[1,128,16,16]` 面板，输出为 `[16,1]`。

调用方预分配连续 ND 输出。所有张量均为 NPU 存储、零偏移、地址32字节对齐，输出存储与输入、权重分离。公开 ACLNN 入口校验原始张量的逻辑和物理描述符，再调用内部执行入口；CANN 传给 tiling 的 NZ storage shape 可为规范化的 `[K,N]` 或上述四维物理 shape。
