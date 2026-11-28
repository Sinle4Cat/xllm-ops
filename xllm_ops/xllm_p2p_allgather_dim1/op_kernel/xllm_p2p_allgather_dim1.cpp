/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "xllm_p2p_allgather_dim1_tiling.h"
#include "catccos_comm/kernel/p2p_allgather_dim1_kernel.hpp"

extern "C" __global__ __aicore__ void xllm_p2p_allgather_dim1(
    GM_ADDR x, GM_ADDR local_ipc, GM_ADDR peer_ipc, GM_ADDR local_gen,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmP2pAllgatherDim1TilingData);
    GET_TILING_DATA(td, tiling);

    using ArchTag = xllm::catccos_comm::arch::DefaultArchTag;

    if (TILING_KEY_IS(1)) {
        using CommAdapter = xllm::catccos_comm::arch::DirectIpcCommAdapter<ArchTag>;
        using Kernel = xllm::catccos_comm::kernel::P2pAllgatherDim1Kernel<
            ArchTag, CommAdapter, 2U, 32768U>;

        typename Kernel::Params params{
            x,
            local_gen,
            out,
            typename CommAdapter::Params(local_ipc, peer_ipc, td.rank),
            td.numRows,
            td.rowCols,
            td.numCores,
            td.expectedWorldSize};
        Kernel kernel;
        kernel(params);
    } else if (TILING_KEY_IS(2)) {
        using CommAdapter = xllm::catccos_comm::arch::ShmemCommAdapter<ArchTag>;
        using Kernel = xllm::catccos_comm::kernel::P2pAllgatherDim1Kernel<
            ArchTag, CommAdapter, 2U, 32768U>;

        typename Kernel::Params params{
            x,
            local_gen,
            out,
            typename CommAdapter::Params(local_ipc),
            td.numRows,
            td.rowCols,
            td.numCores,
            td.expectedWorldSize};
        Kernel kernel;
        kernel(params);
    }
}
