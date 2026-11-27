// Preserve upstream arch35/A5 target.
#if defined(GDN_PREFILL_TARGET_A5) ||                  \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || \
    (defined(__CCE_AICORE__) && __CCE_AICORE__ == 310)
#include "arch35/mega_gdn_mtp_decode.cpp"
#else
/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "mega_gdn_mtp_decode_opt_kernel.h"

struct MegaGdnMtpDecodeTilingData {
  int64_t batch_size;
  int64_t sequence_length;
  int64_t num_k_heads;
  int64_t num_v_heads;
  int64_t state_index_width;
};

extern "C" __global__ __aicore__ void mega_gdn_mtp_decode(
    GM_ADDR qkv,
    GM_ADDR z,
    GM_ADDR b,
    GM_ADDR a,
    GM_ADDR convWeight,
    GM_ADDR convState,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR ssmState,
    GM_ADDR readStateIndices,
    GM_ADDR writeStateIndices,
    GM_ADDR numAcceptedTokens,
    GM_ADDR normWeight,
    GM_ADDR convOut,
    GM_ADDR convStateOut,
    GM_ADDR ssmStateOut,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  KERNEL_TASK_TYPE(204, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(214, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(200, KERNEL_TYPE_MIX_AIV_1_0);
  KERNEL_TASK_TYPE(210, KERNEL_TYPE_MIX_AIV_1_0);
  if ASCEND_IS_AIC {
    return;
  }
  REGISTER_TILING_DEFAULT(MegaGdnMtpDecodeTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaGdnMtpDecodeTilingData, td, tiling);
  (void)workspace;

  const int32_t B   = static_cast<int32_t>(td.batch_size);
  const int32_t S   = static_cast<int32_t>(td.sequence_length);
  const int32_t NK  = static_cast<int32_t>(td.num_k_heads);
  const int32_t NV  = static_cast<int32_t>(td.num_v_heads);
  const int32_t SIW = static_cast<int32_t>(td.state_index_width);

  auto* pQkv = reinterpret_cast<__gm__ bfloat16_t*>(qkv);
  auto* pZ   = reinterpret_cast<__gm__ bfloat16_t*>(z);
  auto* pB   = reinterpret_cast<__gm__ bfloat16_t*>(b);
  auto* pA   = reinterpret_cast<__gm__ bfloat16_t*>(a);
  auto* pCW  = reinterpret_cast<__gm__ bfloat16_t*>(convWeight);
  auto* pCS  = reinterpret_cast<__gm__ bfloat16_t*>(convState);
  auto* pAL  = reinterpret_cast<__gm__ float*>(aLog);
  auto* pDT  = reinterpret_cast<__gm__ float*>(dtBias);
  auto* pSS  = reinterpret_cast<__gm__ float*>(ssmState);
  auto* pRI  = reinterpret_cast<__gm__ int32_t*>(readStateIndices);
  auto* pWI  = reinterpret_cast<__gm__ int32_t*>(writeStateIndices);
  auto* pAcc = reinterpret_cast<__gm__ int32_t*>(numAcceptedTokens);
  auto* pNW  = reinterpret_cast<__gm__ bfloat16_t*>(normWeight);
  auto* pCO  = reinterpret_cast<__gm__ bfloat16_t*>(convOut);
  auto* pCSO = reinterpret_cast<__gm__ bfloat16_t*>(convStateOut);
  auto* pSSO = reinterpret_cast<__gm__ float*>(ssmStateOut);
  auto* pOut = reinterpret_cast<__gm__ bfloat16_t*>(out);

  if (TILING_KEY_IS(104)) {
    mega_gdn_mtp_opt::RunFusedQkGroup<true, 4>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, 4, NK, NV);
  } else if (TILING_KEY_IS(114)) {
    mega_gdn_mtp_opt::RunFusedQkGroup<false, 4>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, 4, NK, NV);
  } else if (TILING_KEY_IS(100)) {
    mega_gdn_mtp_opt::RunFusedQkGroup<true, 0>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, S, NK, NV);
  } else if (TILING_KEY_IS(110)) {
    mega_gdn_mtp_opt::RunFusedQkGroup<false, 0>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, S, NK, NV);
  } else if (TILING_KEY_IS(204)) {
    mega_gdn_mtp_opt::RunHeadBalanced<true, 4>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, 4, NK, NV, 1);
  } else if (TILING_KEY_IS(214)) {
    mega_gdn_mtp_opt::RunHeadBalanced<false, 4>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, 4, NK, NV, 1);
  } else if (TILING_KEY_IS(200)) {
    mega_gdn_mtp_opt::RunHeadBalanced<true, 0>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, S, NK, NV, SIW);
  } else if (TILING_KEY_IS(210)) {
    mega_gdn_mtp_opt::RunHeadBalanced<false, 0>(
        pQkv, pZ, pB, pA, pCW, pCS, pAL, pDT, pSS, pRI, pWI, pAcc, pNW,
        pCO, pCSO, pSSO, pOut, B, S, NK, NV, SIW);
  }
}

#endif
