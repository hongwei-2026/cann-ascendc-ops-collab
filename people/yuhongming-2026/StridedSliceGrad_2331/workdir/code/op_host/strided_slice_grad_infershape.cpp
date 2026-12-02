/*!
 * \file strided_slice_grad_infershape.cpp
 * \brief 输出 shape = shape 张量取值；禁止在无常量时填 -1（ACLNN 易 bad_alloc）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static constexpr size_t kInShape = 0;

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

static bool ShapeFullyKnown(const gert::Shape& shape)
{
    const size_t n = shape.GetDimNum();
    if (n == 0) {
        return true; // scalar ok
    }
    for (size_t i = 0; i < n; ++i) {
        if (shape.GetDim(i) < 0) {
            return false;
        }
    }
    return true;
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

    // ACLNN 常已带上 out 的静态 shape：保留之，切勿改成全 -1（会触发 Host bad_alloc）
    if (ShapeFullyKnown(*yShape) && (yShape->GetDimNum() > 0 || yShape->IsScalar())) {
        return ge::GRAPH_SUCCESS;
    }

    // 无常量且 out 未知：失败，避免写 -1 维
    return ge::GRAPH_FAILED;
}

// 仅 shape 值依赖 InferShape；begin/end/strides 交给 TilingInputsDataDependency
IMPL_OP_INFERSHAPE(StridedSliceGrad)
    .InferShape(InferShapeStridedSliceGrad)
    .InputsDataDependency({kInShape});

} // namespace ops
