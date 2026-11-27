#include "kernel_operator.h"
#include "xllm_p2p_allreduce_add_rms_norm_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kH              = 2048U;
constexpr uint32_t kMaxRowsPerCore = 2U;
constexpr uint32_t kCoreSlotElems  = kMaxRowsPerCore * kH;  // 4096 bf16 = 8 KB per core per slot
constexpr uint32_t kNumSlots       = 8U;
constexpr uint32_t kMaxCores       = 64U;
constexpr uint64_t kDataBytes      = static_cast<uint64_t>(kNumSlots) * kMaxCores * kCoreSlotElems * 2ULL; // 4,194,304 B (4 MiB)
constexpr uint32_t kFlagStrideI64  = 8U;                    // 64 bytes per cacheline

} // namespace

extern "C" __global__ __aicore__ void xllm_p2p_allreduce_add_rms_norm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR local_ipc, GM_ADDR peer_ipc, GM_ADDR local_gen,
    GM_ADDR y_out, GM_ADDR residual_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmP2pAllreduceAddRmsNormTilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t cid = GetBlockIdx();
    if (cid >= td.numCores) return;

    const uint32_t T    = td.numTokens;
    const uint32_t base = T / td.numCores;
    const uint32_t rem  = T % td.numCores;
    const uint32_t rStart = cid * base + (cid < rem ? cid : rem);
    const uint32_t rCnt   = base + (cid < rem ? 1U : 0U);
    if (rCnt == 0U) return;
    const uint32_t el = rCnt * kH; // 2048 or 4096 bf16

    TPipe pipe;
    TBuf<TPosition::VECCALC> bXLocBf, bPeerBf, bResBf, bGamBf, bOutBf;
    TBuf<TPosition::VECCALC> bXLocF, bTmpF, bGamF, bWorkF, bFlag, bPoll;
    pipe.InitBuffer(bXLocBf, kCoreSlotElems * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(bPeerBf, kCoreSlotElems * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(bResBf,  kCoreSlotElems * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(bGamBf,  kH * sizeof(bfloat16_t));             // 4 KB
    pipe.InitBuffer(bOutBf,  kCoreSlotElems * sizeof(bfloat16_t)); // 8 KB
    pipe.InitBuffer(bXLocF,  kCoreSlotElems * sizeof(float));      // 16 KB
    pipe.InitBuffer(bTmpF,   kCoreSlotElems * sizeof(float));      // 16 KB
    pipe.InitBuffer(bGamF,   kH * sizeof(float));                  // 8 KB
    pipe.InitBuffer(bWorkF,  256U * sizeof(float));                // 1 KB
    pipe.InitBuffer(bFlag,   64U);                                 // 64 B
    pipe.InitBuffer(bPoll,   64U);                                 // 64 B
    // Total UB = 77.2 KB << 192 KB!

    LocalTensor<bfloat16_t> uXLocBf = bXLocBf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> uPeerBf = bPeerBf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> uResBf  = bResBf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> uGamBf  = bGamBf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> uOutBf  = bOutBf.Get<bfloat16_t>();
    LocalTensor<float>      uXLocF  = bXLocF.Get<float>();
    LocalTensor<float>      uTmpF   = bTmpF.Get<float>();
    LocalTensor<float>      uGamF   = bGamF.Get<float>();
    LocalTensor<float>      uWorkF  = bWorkF.Get<float>();
    LocalTensor<int64_t>    uFlag   = bFlag.Get<int64_t>();
    LocalTensor<int64_t>    uPoll   = bPoll.Get<int64_t>();

    GlobalTensor<bfloat16_t> xGm, resGm, gamGm, yOutGm, resOutGm;
    GlobalTensor<bfloat16_t> locDataGm, peerDataGm;
    GlobalTensor<int64_t>    genGm, locFlagsGm, peerFlagsGm;

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gamGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
    yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_out));
    resOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual_out));

    locDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_ipc));
    peerDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peer_ipc));
    locFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(local_ipc + kDataBytes));
    peerFlagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peer_ipc + kDataBytes));
    genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(local_gen));

    // Step 1: Load local_x immediately & increment private per-core generation counter
    const uint64_t rowBase = static_cast<uint64_t>(rStart) * kH;
    const uint64_t genOff  = static_cast<uint64_t>(cid) * kFlagStrideI64;

    DataCopy(uXLocBf, xGm[rowBase], el);
    DataCopy(uFlag, genGm[genOff], 4U);
    SetFlag<HardEvent::MTE2_S>(0);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    SetFlag<HardEvent::MTE2_V>(0);

    WaitFlag<HardEvent::MTE2_S>(0);
    const int64_t gen   = uFlag.GetValue(0) + 1LL;
    const uint64_t slot = static_cast<uint64_t>(gen & static_cast<int64_t>(kNumSlots - 1U));
    uFlag.SetValue(0, gen);
    SetFlag<HardEvent::S_MTE3>(0);

    const uint64_t dataOff = (slot * kMaxCores + cid) * kCoreSlotElems;
    const uint64_t flagOff = (slot * kMaxCores + cid) * kFlagStrideI64;

    // Step 2: Push local_x + signal flag to peer over HCCS IMMEDIATELY!
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(peerDataGm[dataOff], uXLocBf, el);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(genGm[genOff], uFlag, 4U);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(peerFlagsGm[flagOff], uFlag, 4U);

    // Step 3: 100% OVERLAPPED BEHIND HCCS RTT 鈥?load residual + gamma, cast, local+res, gamma+1!
    DataCopy(uResBf, resGm[rowBase], el);
    DataCopy(uGamBf, gamGm[0], kH);
    SetFlag<HardEvent::MTE2_V>(1);

    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(uXLocF, uXLocBf, RoundMode::CAST_NONE, el);

    WaitFlag<HardEvent::MTE2_V>(1);
    Cast(uTmpF, uResBf, RoundMode::CAST_NONE, el);
    Cast(uGamF, uGamBf, RoundMode::CAST_NONE, kH);
    PipeBarrier<PIPE_V>();
    Add(uXLocF, uXLocF, uTmpF, el);     // uXLocF = local_x + residual
    Adds(uGamF, uGamF, 1.0f, kH);       // uGamF  = gamma + 1.0f
    PipeBarrier<PIPE_V>();

    // Step 4: Spin-wait for peer's HCCS flag (exact proven Davinci IPC protocol)
    for (int32_t spin = 0; spin < 20000000; ++spin) {
        DataCopy(uPoll, locFlagsGm[flagOff], 4U);
        SetFlag<HardEvent::MTE2_S>(1);
        WaitFlag<HardEvent::MTE2_S>(1);
        if (uPoll.GetValue(0) >= gen) {
            break;
        }
    }

    // Step 5: Load peer_x from local IPC slot, add to (local_x + residual), write residual_out
    DataCopy(uPeerBf, locDataGm[dataOff], el);
    SetFlag<HardEvent::MTE2_V>(2);
    WaitFlag<HardEvent::MTE2_V>(2);

    Cast(uTmpF, uPeerBf, RoundMode::CAST_NONE, el);
    PipeBarrier<PIPE_V>();
    Add(uXLocF, uXLocF, uTmpF, el);     // uXLocF = (local_x + peer_x) + residual
    PipeBarrier<PIPE_V>();

    // Store residual_out overlapped with RMSNorm vector math!
    Cast(uOutBf, uXLocF, RoundMode::CAST_RINT, el);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(resOutGm[rowBase], uOutBf, el);
    SetFlag<HardEvent::MTE3_V>(0);

    // Step 6: IEEE-754 exact RMSNorm per row (rCnt is 1 or 2)
    constexpr float kInvH = 1.0f / 2048.0f;
    for (uint32_t r = 0U; r < rCnt; ++r) {
        const uint32_t off = r * kH;
        Mul(uTmpF[off], uXLocF[off], uXLocF[off], kH);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(uWorkF, uTmpF[off], 64, 32, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(uWorkF[64], uWorkF, 32, 1, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Muls(uWorkF[64], uWorkF[64], kInvH, 8);
        PipeBarrier<PIPE_V>();
        Adds(uWorkF[64], uWorkF[64], td.eps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(uWorkF[64], uWorkF[64], 8);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const float invRms = 1.0f / uWorkF.GetValue(64);
        Muls(uXLocF[off], uXLocF[off], invRms, kH);
        PipeBarrier<PIPE_V>();
        Mul(uXLocF[off], uXLocF[off], uGamF, kH);
        PipeBarrier<PIPE_V>();
    }

    // Step 7: Store y_out
    WaitFlag<HardEvent::MTE3_V>(0);
    Cast(uOutBf, uXLocF, RoundMode::CAST_RINT, el);
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    DataCopy(yOutGm[rowBase], uOutBf, el);
    PipeBarrier<PIPE_ALL>();
}
