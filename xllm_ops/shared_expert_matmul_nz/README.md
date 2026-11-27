# SharedExpertMatmulNz

一次发射完成共享专家的两次 BF16 矩阵乘法：

```text
gate_up_out = x @ gate_up
scalar_out = x @ scalar
```

| 张量 | 数据类型 | 逻辑形状 | 格式 | 物理形状 |
| --- | --- | --- | --- | --- |
| x | BF16 | [16, 2048] | ND | [16, 2048] |
| gate_up | BF16 | [2048, 512] | FRACTAL_NZ | [32, 128, 16, 16] |
| scalar | BF16 | [2048, 1] | FRACTAL_NZ | [1, 128, 16, 16] |
| gate_up_out | BF16 | [16, 512] | 连续 ND | [16, 512] |
| scalar_out | BF16 | [16, 1] | 连续 ND | [16, 1] |

权重按矩乘右矩阵 `B[K,N]` 准备，NZ 轴顺序为 `[N1,K1,K0,N0]`，内块均为 16。模型以 `W[N,K]` 保存权重时，加载阶段先转置为连续 `B[K,N]`，再转为真正的 FRACTAL_NZ。单列权重在 NZ 中补齐到 16 列，算子只写出逻辑首列。输入和输出应使用独立存储。

支持 `Ascend910_9382`，OPP 注册平台为 `ascend910_93`，固定 M16/K2048、N512+N1。其余形状由调用方选择原有矩乘路径。两输出均为矩乘结果，后续可分别用于 `silu_and_mul` 和 `sigmoid`。

构建时将 `shared_expert_matmul_nz` 加入 `--ops` 列表。安装 OPP 包后包含生成的 `aclnn_shared_expert_matmul_nz.h`，按下列顺序调用：

```cpp
aclnnSharedExpertMatmulNzGetWorkspaceSize(
    x, gateUp, scalar, gateUpOut, scalarOut, &workspaceSize, &executor);
// 按 workspaceSize 分配 workspace。
aclnnSharedExpertMatmulNz(workspace, workspaceSize, executor, stream);
```

调用方预先分配两份连续 ND 输出，顺序为宽投影 `[16,512]`、单列投影 `[16,1]`。工作区大小以查询返回值为准；内核只使用核内缓冲。
