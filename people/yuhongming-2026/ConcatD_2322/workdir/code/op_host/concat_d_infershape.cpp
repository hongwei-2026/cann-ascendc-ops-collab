/*!
 * \file concat_d_infershape.cpp
 * \brief ConcatD 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    const size_t inputNum = context->GetComputeNodeInputNum();
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* firstShape = context->GetInputShape(0);
    if (firstShape == nullptr) {
        firstShape = context->GetDynamicInputShape(0, 0);
    }
    if (firstShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t concatDim = 0;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            concatDim = *dimPtr;
        }
    }

    const size_t rank = firstShape->GetDimNum();
    if (rank == 0) {
        // scalar 视为 1 维长度为 1
        gert::Shape* outputShape = context->GetOutputShape(0);
        if (outputShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        outputShape->SetDimNum(1);
        int64_t total = static_cast<int64_t>(inputNum);
        outputShape->SetDim(0, total);
        return ge::GRAPH_SUCCESS;
    }

    if (concatDim < 0) {
        concatDim += static_cast<int64_t>(rank);
    }
    if (concatDim < 0 || concatDim >= static_cast<int64_t>(rank)) {
        return ge::GRAPH_FAILED;
    }

    int64_t concatLen = 0;
    for (size_t i = 0; i < inputNum; ++i) {
        const gert::Shape* shape = context->GetInputShape(i);
        if (shape == nullptr) {
            shape = context->GetDynamicInputShape(0, i);
        }
        if (shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (shape->GetDimNum() != rank) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < rank; ++d) {
            if (static_cast<int64_t>(d) == concatDim) {
                continue;
            }
            if (shape->GetDim(d) != firstShape->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
        concatLen += shape->GetDim(static_cast<size_t>(concatDim));
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *firstShape;
    outputShape->SetDim(static_cast<size_t>(concatDim), concatLen);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);

} // namespace ops
