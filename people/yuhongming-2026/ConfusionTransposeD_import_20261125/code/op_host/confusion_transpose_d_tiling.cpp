/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_DIM = CONFUSION_TRANSPOSE_D_MAX_DIM;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t RESERVED_UB = 8 * 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t GetTypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8;
        default:
            return 4;
    }
}

static uint64_t GetSchModeByTypeSize(int64_t typeSize)
{
    if (typeSize == 1) {
        return GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_2);
    }
    if (typeSize == 2) {
        return GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0);
    }
    if (typeSize == 8) {
        return GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_3);
    }
    return GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1);
}

static ge::graphStatus FillLogicalShapes(
    gert::TilingContext* context, int64_t* srcShape, int64_t* dstShape, int64_t* permOut, int64_t& dimNum,
    int64_t& totalNum)
{
    auto xStorage = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    const gert::Shape xShape = EnsureNotScalar(xStorage->GetStorageShape());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::TypedContinuousVector<int64_t>* permAttr = attrs->GetListInt(0);
    const gert::TypedContinuousVector<int64_t>* shapeAttr = attrs->GetListInt(1);
    const bool* transposeFirst = attrs->GetAttrPointer<bool>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, permAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, transposeFirst);

    const int64_t* permData = permAttr->GetData();
    const int64_t* shapeData = shapeAttr->GetData();
    const size_t permSize = permAttr->GetSize();
    const size_t shapeSize = shapeAttr->GetSize();

    for (int64_t i = 0; i < MAX_DIM; ++i) {
        srcShape[i] = 1;
        dstShape[i] = 1;
        permOut[i] = i;
    }

    // ConfusionTransposeD = view(reshape) + transpose. Equivalent pure transpose shapes:
    // transpose_first=true : src=xShape, dst[i]=xShape[perm[i]]
    // transpose_first=false: src=shapeAttr, dst[i]=shapeAttr[perm[i]]
    if (*transposeFirst) {
        dimNum = static_cast<int64_t>(xShape.GetDimNum());
        OP_CHECK_IF(
            dimNum <= 0 || dimNum > MAX_DIM || static_cast<int64_t>(permSize) != dimNum,
            OP_LOGE(context, "invalid dim/perm for transpose_first=true"), return ge::GRAPH_FAILED);
        totalNum = 1;
        for (int64_t i = 0; i < dimNum; ++i) {
            srcShape[i] = xShape.GetDim(i);
            OP_CHECK_IF(srcShape[i] <= 0, OP_LOGE(context, "src dim <= 0"), return ge::GRAPH_FAILED);
            totalNum *= srcShape[i];
            permOut[i] = permData[i];
        }
        for (int64_t i = 0; i < dimNum; ++i) {
            OP_CHECK_IF(
                permOut[i] < 0 || permOut[i] >= dimNum, OP_LOGE(context, "perm out of range"),
                return ge::GRAPH_FAILED);
            dstShape[i] = srcShape[permOut[i]];
        }
        // shape attr must keep same volume (view after transpose)
        int64_t shapeProd = 1;
        for (size_t i = 0; i < shapeSize; ++i) {
            OP_CHECK_IF(shapeData[i] <= 0, OP_LOGE(context, "shape attr dim <= 0"), return ge::GRAPH_FAILED);
            shapeProd *= shapeData[i];
        }
        OP_CHECK_IF(shapeProd != totalNum, OP_LOGE(context, "shape volume mismatch"), return ge::GRAPH_FAILED);
    } else {
        dimNum = static_cast<int64_t>(shapeSize);
        OP_CHECK_IF(
            dimNum <= 0 || dimNum > MAX_DIM || static_cast<int64_t>(permSize) != dimNum,
            OP_LOGE(context, "invalid dim/perm for transpose_first=false"), return ge::GRAPH_FAILED);
        totalNum = 1;
        for (int64_t i = 0; i < dimNum; ++i) {
            srcShape[i] = shapeData[i];
            OP_CHECK_IF(srcShape[i] <= 0, OP_LOGE(context, "shape attr dim <= 0"), return ge::GRAPH_FAILED);
            totalNum *= srcShape[i];
            permOut[i] = permData[i];
        }
        int64_t xProd = 1;
        for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
            OP_CHECK_IF(xShape.GetDim(i) <= 0, OP_LOGE(context, "x dim <= 0"), return ge::GRAPH_FAILED);
            xProd *= xShape.GetDim(i);
        }
        OP_CHECK_IF(xProd != totalNum, OP_LOGE(context, "x/shape volume mismatch"), return ge::GRAPH_FAILED);
        for (int64_t i = 0; i < dimNum; ++i) {
            OP_CHECK_IF(
                permOut[i] < 0 || permOut[i] >= dimNum, OP_LOGE(context, "perm out of range"),
                return ge::GRAPH_FAILED);
            dstShape[i] = srcShape[permOut[i]];
        }
    }

    // perm must be a permutation of [0, dim)
    int64_t seen = 0;
    for (int64_t i = 0; i < dimNum; ++i) {
        seen |= (1LL << permOut[i]);
    }
    OP_CHECK_IF(seen != ((1LL << dimNum) - 1), OP_LOGE(context, "perm is not a permutation"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ConfusionTransposeDTilingData* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t srcShape[MAX_DIM] = {0};
    int64_t dstShape[MAX_DIM] = {0};
    int64_t perm[MAX_DIM] = {0};
    int64_t dimNum = 0;
    int64_t totalNum = 0;
    OP_CHECK_IF(
        FillLogicalShapes(context, srcShape, dstShape, perm, dimNum, totalNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "FillLogicalShapes error"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const int64_t typeSize = GetTypeSize(inputDesc->GetDataType());

    int64_t isIdentity = 1;
    for (int64_t i = 0; i < dimNum; ++i) {
        if (perm[i] != i) {
            isIdentity = 0;
            break;
        }
    }

    int64_t srcStrides[MAX_DIM] = {0};
    if (dimNum > 0) {
        srcStrides[dimNum - 1] = 1;
        for (int64_t i = dimNum - 2; i >= 0; --i) {
            srcStrides[i] = srcStrides[i + 1] * srcShape[i + 1];
        }
    }

    // Split across cores by elements
    int64_t usedCoreNum = totalNum < coreNum ? totalNum : coreNum;
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = CeilDiv(totalNum, usedCoreNum);
    if (blockFactor <= 0) {
        blockFactor = 1;
    }

    // UB tile: inQueue + outQueue, each with BUFFER_NUM buffers
    constexpr int64_t kQueueCount = 2;
    int64_t usableUb = static_cast<int64_t>(ubSize) > RESERVED_UB ?
        static_cast<int64_t>(ubSize) - RESERVED_UB :
        static_cast<int64_t>(ubSize) / 2;
    int64_t ubFactor = usableUb / (BUFFER_NUM * kQueueCount * typeSize);
    int64_t blockAlign = GetUbBlockSize(context) / typeSize;
    if (blockAlign < 1) {
        blockAlign = 32 / typeSize;
        if (blockAlign < 1) {
            blockAlign = 1;
        }
    }
    if (ubFactor < blockAlign) {
        ubFactor = blockAlign;
    }
    ubFactor = FloorAlign(ubFactor, blockAlign);
    // Cap tile by per-core work; keep at least one block-aligned chunk
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
        if (ubFactor < blockAlign) {
            ubFactor = blockAlign;
        } else {
            ubFactor = FloorAlign(ubFactor, blockAlign);
            if (ubFactor < blockAlign) {
                ubFactor = blockAlign;
            }
        }
    }
    if (ubFactor <= 0) {
        ubFactor = blockAlign;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->dimNum = dimNum;
    tiling->isIdentity = isIdentity;
    for (int64_t i = 0; i < MAX_DIM; ++i) {
        tiling->srcShape[i] = (i < dimNum) ? srcShape[i] : 0;
        tiling->dstShape[i] = (i < dimNum) ? dstShape[i] : 0;
        tiling->perm[i] = (i < dimNum) ? perm[i] : 0;
        tiling->srcStrides[i] = (i < dimNum) ? srcStrides[i] : 0;
    }

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(GetSchModeByTypeSize(typeSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling
