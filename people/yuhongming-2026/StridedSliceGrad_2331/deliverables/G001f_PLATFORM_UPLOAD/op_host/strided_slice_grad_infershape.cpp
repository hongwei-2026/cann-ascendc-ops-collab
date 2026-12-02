/* G001f: Tensor ACLNN supplies the allocated output shape; no input value reads. */
#include <cstddef>
#include <cstdint>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeStridedSliceGrad(gert::InferShapeContext* context)
{
    auto* output = context->GetOutputShape(0);
    const auto* shapeInput = context->GetInputShape(0);
    if (output == nullptr || shapeInput == nullptr || shapeInput->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = shapeInput->GetDim(0);
    if (rank < 0 || rank > 8 || static_cast<int64_t>(output->GetDimNum()) != rank) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < output->GetDimNum(); ++i) {
        if (output->GetDim(i) < 0) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(StridedSliceGrad).InferShape(InferShapeStridedSliceGrad);
} // namespace ops
