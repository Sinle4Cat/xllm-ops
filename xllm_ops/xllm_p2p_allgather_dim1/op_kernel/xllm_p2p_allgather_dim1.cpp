#include "kernel_operator.h"
#include "xllm_p2p_allgather_dim1_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kRingSlots    = 2U;
constexpr uint64_t kSlotElems    = 8388608ULL;                   // 16 MB bf16 per slot
constexpr uint64_t kRingBytes    = 2ULL * kSlotElems * 2ULL;     // 32 MB total ring (matches kAgRingBytes)
constexpr uint32_t kFlagStrideI64 = 8U;                          // 64 B per cacheline
constexpr uint32_t kTile         = 32768U;                       // 64 KB per buffer (x2 = 128 KB UB << 192 KB)

} // namespace

extern "C" __global__ __aicore__ void xllm_p2p_allgather_dim1(
    GM_ADDR x, GM_ADDR local_ipc, GM_ADDR peer_ipc, GM_ADDR local_gen,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(XllmP2pAllgatherDim1TilingData);
    GET_TILING_DATA(td, tiling);

    const uint32_t numCores = td.numCores;
    const uint32_t cid = GetBlockIdx();
    if (numCores == 0U || cid >= numCores) return;

    const uint64_t T     = static_cast<uint64_t>(td.numRows);
    const uint64_t C     = static_cast<uint64_t>(td.rowCols);
    const uint64_t numel = T * C;
    const uint64_t rank  = static_cast<uint64_t>(td.rank);

    // 16-elem (32B) aligned contiguous partition across all hardware AIVs (40 on 910B3, 48 on 910B1)
    const uint64_t totalChunks = numel / 16ULL;
    const uint64_t c0 = (static_cast<uint64_t>(cid) * totalChunks) / numCores;
    const uint64_t c1 = (static_cast<uint64_t>(cid + 1U) * totalChunks) / numCores;
    const uint64_t myOff   = c0 * 16ULL;
    const uint64_t myElems = (c1 - c0) * 16ULL;

    TPipe pipe;
    TBuf<TPosition::VECCALC> bFlag, bPoll, bPing, bPong;
    pipe.InitBuffer(bFlag, 64U);
    pipe.InitBuffer(bPoll, 64U);
    pipe.InitBuffer(bPing, kTile * sizeof(bfloat16_t)); // 64 KB
    pipe.InitBuffer(bPong, kTile * sizeof(bfloat16_t)); // 64 KB

    LocalTensor<int64_t>    ubFlag = bFlag.Get<int64_t>();
    LocalTensor<int64_t>    ubPoll = bPoll.Get<int64_t>();
    LocalTensor<bfloat16_t> ub[2]  = {bPing.Get<bfloat16_t>(), bPong.Get<bfloat16_t>()};

    GlobalTensor<int64_t> genGm, locF, peerF;
    genGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(local_gen));
    locF.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(local_ipc + kRingBytes));
    peerF.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(peer_ipc + kRingBytes));

    const uint64_t flagOff = static_cast<uint64_t>(cid) * kFlagStrideI64;
    DataCopy(ubFlag, genGm[flagOff], 4U);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    const int64_t gen   = ubFlag.GetValue(0) + 1LL;
    const uint64_t slot = static_cast<uint64_t>(gen & static_cast<int64_t>(kRingSlots - 1U));
    ubFlag.SetValue(0, gen);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(genGm[flagOff], ubFlag, 4U);

    if (myElems == 0ULL) {
        PipeBarrier<PIPE_MTE3>();
        DataCopy(peerF[flagOff], ubFlag, 4U);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    GlobalTensor<bfloat16_t> inGm, outGm, locR, peerR;
    inGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
    locR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_ipc));
    peerR.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peer_ipc));

    const uint64_t ringBase   = slot * kSlotElems + myOff;
    const uint64_t outRowStr  = 2ULL * C;
    const uint64_t myColOff   = rank * C;
    const uint64_t peerColOff = (1ULL - rank) * C;

    // Phase 1: Double-buffered 64 KB linear push to peer_ring[slot] + signal peer IMMEDIATELY!
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint32_t step = 0U;
    for (uint64_t pos = 0ULL; pos < myElems; pos += kTile, ++step) {
        const uint32_t s  = step & 1U;
        const int32_t  ev = static_cast<int32_t>(s);
        const uint32_t n  = static_cast<uint32_t>((pos + kTile <= myElems) ? kTile : (myElems - pos));
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(ub[s], inGm[myOff + pos], n);
        SetFlag<HardEvent::MTE2_MTE3>(ev);
        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(peerR[ringBase + pos], ub[s], n);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(peerF[flagOff], ubFlag, 4U);

    // Phase 2: 100% OVERLAPPED behind peer's HCCS push 鈥?copy local slice -> out[r, rank*C + c]!
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    step = 0U;
    {
        uint64_t pos = 0ULL;
        uint64_t gpos = myOff;
        uint64_t r = gpos / C;
        uint64_t c = gpos - r * C;
        while (pos < myElems) {
            const uint64_t remRow = C - c;
            const uint64_t remTot = myElems - pos;
            uint64_t n64 = (remRow < remTot) ? remRow : remTot;
            if (n64 > kTile) n64 = kTile;
            const uint32_t n  = static_cast<uint32_t>(n64);
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            DataCopy(ub[s], inGm[gpos], n);
            SetFlag<HardEvent::MTE2_MTE3>(ev);
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            DataCopy(outGm[r * outRowStr + myColOff + c], ub[s], n);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
            pos  += n64;
            gpos += n64;
            c    += n64;
            if (c == C) { c = 0ULL; ++r; }
            ++step;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);

    // Phase 3: Poll peer's completion flag
    for (int32_t spin = 0; spin < 40000000; ++spin) {
        DataCopy(ubPoll, locF[flagOff], 4U);
        SetFlag<HardEvent::MTE2_S>(1);
        WaitFlag<HardEvent::MTE2_S>(1);
        if (ubPoll.GetValue(0) >= gen) {
            break;
        }
    }

    // Phase 4: Copy peer slice from local_ring[slot] -> out[r, (1-rank)*C + c] (64 KB double-buffered!)
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    step = 0U;
    {
        uint64_t pos = 0ULL;
        uint64_t gpos = myOff;
        uint64_t r = gpos / C;
        uint64_t c = gpos - r * C;
        while (pos < myElems) {
            const uint64_t remRow = C - c;
            const uint64_t remTot = myElems - pos;
            uint64_t n64 = (remRow < remTot) ? remRow : remTot;
            if (n64 > kTile) n64 = kTile;
            const uint32_t n  = static_cast<uint32_t>(n64);
            const uint32_t s  = step & 1U;
            const int32_t  ev = static_cast<int32_t>(s);
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            DataCopy(ub[s], locR[ringBase + pos], n);
            SetFlag<HardEvent::MTE2_MTE3>(ev);
            WaitFlag<HardEvent::MTE2_MTE3>(ev);
            DataCopy(outGm[r * outRowStr + peerColOff + c], ub[s], n);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
            pos  += n64;
            gpos += n64;
            c    += n64;
            if (c == C) { c = 0ULL; ++r; }
            ++step;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
}
