#include "log/ops_log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeMegaGdnDecode(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* qkvShape = context->GetInputShape(0);
    const gert::Shape* zShape = context->GetInputShape(1);
    const gert::Shape* convStateShape = context->GetInputShape(5);
    const gert::Shape* ssmStateShape = context->GetInputShape(8);
    if (qkvShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] input 'qkv' (index 0) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (zShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] input 'z' (index 1) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (convStateShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] input 'convState' (index 5) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (ssmStateShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] input 'ssmState' (index 8) shape is nullptr");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* convOutShape = context->GetOutputShape(0);
    if (convOutShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] output 'convOut' (index 0) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* convStateOutShape = context->GetOutputShape(1);
    if (convStateOutShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] output 'convStateOut' (index 1) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* ssmStateOutShape = context->GetOutputShape(2);
    if (ssmStateOutShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] output 'ssmStateOut' (index 2) shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outShape = context->GetOutputShape(3);
    if (outShape == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferShape] output 'out' (index 3) shape is nullptr");
        return ge::GRAPH_FAILED;
    }

    *convOutShape = *qkvShape;
    *convStateOutShape = *convStateShape;
    *ssmStateOutShape = *ssmStateShape;
    *outShape = *zShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaGdnDecode(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OPS_LOG_E(context, "[MegaGdnDecode][InferDataType] context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType qkvDtype = context->GetInputDataType(0);
    const ge::DataType convStateDtype = context->GetInputDataType(5);
    const ge::DataType ssmStateDtype = context->GetInputDataType(8);
    const ge::DataType zDtype = context->GetInputDataType(1);
    context->SetOutputDataType(0, qkvDtype);
    context->SetOutputDataType(1, convStateDtype);
    context->SetOutputDataType(2, ssmStateDtype);
    context->SetOutputDataType(3, zDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaGdnDecode)
    .InferShape(InferShapeMegaGdnDecode)
    .InferDataType(InferDataTypeMegaGdnDecode);

} // namespace ops
