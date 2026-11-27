/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "register/op_def_registry.h"

namespace ops {

class MatmulNzDecode : public OpDef {
 public:
  explicit MatmulNzDecode(const char* name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("weight")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_FRACTAL_NZ})
        .UnknownShapeFormat({ge::FORMAT_FRACTAL_NZ});
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->AICore().AddConfig("ascend910_93");
  }
};

OP_ADD(MatmulNzDecode);

}  // namespace ops
