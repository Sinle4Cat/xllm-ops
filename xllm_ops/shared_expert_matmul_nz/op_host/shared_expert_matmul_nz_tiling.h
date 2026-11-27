/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SharedExpertMatmulNzTilingData)
TILING_DATA_FIELD_DEF(uint32_t, panel_cores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SharedExpertMatmulNz, SharedExpertMatmulNzTilingData)
}  // namespace optiling
