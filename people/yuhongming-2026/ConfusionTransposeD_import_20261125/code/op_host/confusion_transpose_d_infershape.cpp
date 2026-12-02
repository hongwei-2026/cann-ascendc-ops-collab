/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief ConfusionTransposeD 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t kInX = 0;
constexpr size_t kOutY = 0;
constexpr size_t kAttrPerm = 0;
constexpr size_t kAttrShape = 1;
constexpr size_t kAttrTransposeFirst = 2;
} // namespace

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::TypedContinuousVector<int64_t>* perm = attrs->GetListInt(kAttrPerm);
    const gert::TypedContinuousVector<int64_t>* shape = attrs->GetListInt(kAttrShape);
    const bool* transposeFirst = attrs->GetAttrPointer<bool>(kAttrTransposeFirst);
    if (perm == nullptr || shape == nullptr || transposeFirst == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(kInX);
    gert::Shape* yShape = context->GetOutputShape(kOutY);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Unknown rank: pass through
    if (xShape->GetDimNum() == 1 && xShape->GetDim(0) == -2) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }

    const size_t dimNum = shape->GetSize();
    const int64_t* shapeData = shape->GetData();
    const int64_t* permData = perm->GetData();
    yShape->SetDimNum(dimNum);

    if (*transposeFirst) {
        for (size_t i = 0; i < dimNum; ++i) {
            yShape->SetDim(i, shapeData[i]);
        }
    } else {
        if (perm->GetSize() != dimNum) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < dimNum; ++i) {
            if (permData[i] < 0 || static_cast<size_t>(permData[i]) >= dimNum) {
                return ge::GRAPH_FAILED;
            }
            yShape->SetDim(i, shapeData[permData[i]]);
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);

} // namespace ops
