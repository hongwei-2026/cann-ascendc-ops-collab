/*!
 * \file strided_slice_grad_infershape.cpp
 * \brief 输出 shape = 输入 shape 张量的取值。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static constexpr size_t kInShape = 0;
static constexpr size_t kInBegin = 1;
static constexpr size_t kInEnd = 2;
static constexpr size_t kInStrides = 3;

template <typename T>
static void ReadShapeTensor(const gert::Tensor* tensor, gert::Shape& out)
{
    const T* data = tensor->GetData<T>();
    const size_t n = tensor->GetShapeSize();
    out.SetDimNum(0);
    for (size_t i = 0; i < n; ++i) {
        out.AppendDim(static_cast<int64_t>(data[i]));
    }
}

static ge::graphStatus InferShapeStridedSliceGrad(gert::InferShapeContext* context)
{
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Tensor* shapeTensor = context->GetInputTensor(kInShape);
    if (shapeTensor != nullptr && shapeTensor->GetData<uint8_t>() != nullptr) {
        const auto* desc = context->GetInputDesc(kInShape);
        if (desc != nullptr) {
            if (desc->GetDataType() == ge::DT_INT64) {
                ReadShapeTensor<int64_t>(shapeTensor, *yShape);
                return ge::GRAPH_SUCCESS;
            }
            if (desc->GetDataType() == ge::DT_INT32) {
                ReadShapeTensor<int32_t>(shapeTensor, *yShape);
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // shape 非常量：用 shape 张量长度填未知维
    const gert::Shape* shapeMeta = context->GetInputShape(kInShape);
    if (shapeMeta == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = shapeMeta->IsScalar() ? 1 : shapeMeta->GetDim(0);
    if (rank < 0) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }
    if (rank == 0) {
        yShape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }
    yShape->SetDimNum(static_cast<size_t>(rank));
    for (int64_t i = 0; i < rank; ++i) {
        yShape->SetDim(static_cast<size_t>(i), -1);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(StridedSliceGrad)
    .InferShape(InferShapeStridedSliceGrad)
    .InputsDataDependency({kInShape, kInBegin, kInEnd, kInStrides});

} // namespace ops
