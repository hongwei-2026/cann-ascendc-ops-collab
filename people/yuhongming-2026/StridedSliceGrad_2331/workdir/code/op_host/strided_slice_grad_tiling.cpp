/* G001f: never dereference Tensor input data in Host tiling. */
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "op_common/log/log.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {
constexpr int64_t kInDy = 4;

static bool CountElements(const gert::Shape& shape, int64_t& count)
{
    count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || (dim > 0 && count > std::numeric_limits<int64_t>::max() / dim)) {
            return false;
        }
        count *= dim;
    }
    return true;
}

static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<StridedSliceGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const auto* output = context->GetOutputShape(0);
    const auto* dy = context->GetInputShape(kInDy);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    OP_CHECK_NULL_WITH_CONTEXT(context, dy);
    const gert::Shape& yShape = output->GetStorageShape();
    tiling->rank = static_cast<int64_t>(yShape.GetDimNum());
    OP_CHECK_IF(tiling->rank > STRIDED_SLICE_GRAD_MAX_RANK, OP_LOGE(context, "output rank exceeds 8"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CountElements(yShape, tiling->totalY) || !CountElements(dy->GetStorageShape(), tiling->totalDy),
                OP_LOGE(context, "unknown or overflowing shape"), return ge::GRAPH_FAILED);

    int64_t lengths[4] = {};
    const auto* indexDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexDesc);
    const auto indexType = indexDesc->GetDataType();
    OP_CHECK_IF(indexType != ge::DT_INT32 && indexType != ge::DT_INT64,
                OP_LOGE(context, "unsupported index type"), return ge::GRAPH_FAILED);
    for (size_t i = 0; i < 4; ++i) {
        const auto* input = context->GetInputShape(i);
        const auto* desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, input);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(input->GetStorageShape().GetDimNum() != 1 ||
                        !CountElements(input->GetStorageShape(), lengths[i]) ||
                        lengths[i] > STRIDED_SLICE_GRAD_MAX_RANK || desc->GetDataType() != indexType,
                    OP_LOGE(context, "invalid index metadata"), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(lengths[0] != tiling->rank || lengths[1] != lengths[2] || lengths[1] != lengths[3],
                OP_LOGE(context, "index length mismatch"), return ge::GRAPH_FAILED);
    tiling->indexBytes = indexType == ge::DT_INT64 ? 8 : 4;
    tiling->numSpecs = lengths[1];
    tiling->ubFactor = 2048;
    for (int64_t i = 0; i < STRIDED_SLICE_GRAD_MAX_RANK; ++i) {
        tiling->outShape[i] = i < tiling->rank ? yShape.GetDim(i) : 0;
    }

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    tiling->beginMask = attrs->GetAttrPointer<int64_t>(0) ? *attrs->GetAttrPointer<int64_t>(0) : 0;
    tiling->endMask = attrs->GetAttrPointer<int64_t>(1) ? *attrs->GetAttrPointer<int64_t>(1) : 0;
    tiling->ellipsisMask = attrs->GetAttrPointer<int64_t>(2) ? *attrs->GetAttrPointer<int64_t>(2) : 0;
    tiling->newAxisMask = attrs->GetAttrPointer<int64_t>(3) ? *attrs->GetAttrPointer<int64_t>(3) : 0;
    tiling->shrinkAxisMask = attrs->GetAttrPointer<int64_t>(4) ? *attrs->GetAttrPointer<int64_t>(4) : 0;

    const auto* dyDesc = context->GetInputDesc(kInDy);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDesc);
    const auto dyType = dyDesc->GetDataType();
    uint64_t key = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_1);
    if (dyType == ge::DT_FLOAT16) {
        key = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_0);
    } else if (dyType == ge::DT_BF16) {
        key = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_2);
    } else if (dyType != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    workspace[0] = static_cast<size_t>(16) * 1024 * 1024;
    raw->SetDataSize(sizeof(StridedSliceGradTilingData));
    context->SetBlockDim(1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForStridedSliceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct StridedSliceGradCompileInfo {};
IMPL_OP_OPTILING(StridedSliceGrad)
    .Tiling(StridedSliceGradTilingFunc)
    .TilingParse<StridedSliceGradCompileInfo>(TilingParseForStridedSliceGrad);
} // namespace optiling
