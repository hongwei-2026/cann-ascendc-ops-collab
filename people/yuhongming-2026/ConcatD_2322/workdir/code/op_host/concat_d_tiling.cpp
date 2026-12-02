/*!
 * \file concat_d_tiling.cpp
 * \brief ConcatD 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_BLOCK = 32;
constexpr int64_t UB_RESERVE = 8 * 1024;
constexpr int64_t BUFFER_NUM = 2;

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

static int64_t GetDtypeSize(ge::DataType dtype)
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
            return 0;
    }
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // DYNAMIC 输入：优先用 IR instance 数；folded 场景下也可能走 GetComputeNodeInputNum
    size_t inputNumRaw = 0;
    const auto* insInfo = context->GetIrInputInstanceInfo(0);
    if (insInfo != nullptr) {
        inputNumRaw = insInfo->GetInstanceNum();
    }
    if (inputNumRaw == 0) {
        inputNumRaw = context->GetComputeNodeInputNum();
    }
    OP_CHECK_IF(inputNumRaw == 0, OP_LOGE(context, "inputNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inputNumRaw > static_cast<size_t>(CONCAT_D_MAX_INPUT),
        OP_LOGE(context, "inputNum %zu exceeds max %ld", inputNumRaw, CONCAT_D_MAX_INPUT), return ge::GRAPH_FAILED);
    const int64_t inputNum = static_cast<int64_t>(inputNumRaw);

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const int64_t dtypeSize = GetDtypeSize(inputDesc->GetDataType());
    OP_CHECK_IF(dtypeSize <= 0, OP_LOGE(context, "unsupported dtype"), return ge::GRAPH_FAILED);

    int64_t concatDim = 0;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            concatDim = *dimPtr;
        }
    }

    // folded DYNAMIC：用 GetDynamicInputShape(0, i) 取第 i 个实例 shape
    const gert::StorageShape* firstStorage = context->GetDynamicInputShape(0, 0);
    if (firstStorage == nullptr) {
        firstStorage = context->GetInputShape(0);
    }
    OP_CHECK_NULL_WITH_CONTEXT(context, firstStorage);
    const gert::Shape& firstShape = firstStorage->GetStorageShape();
    int64_t rank = static_cast<int64_t>(firstShape.GetDimNum());
    if (rank == 0) {
        rank = 1;
        concatDim = 0;
    }
    if (concatDim < 0) {
        concatDim += rank;
    }
    OP_CHECK_IF(
        concatDim < 0 || concatDim >= rank, OP_LOGE(context, "concat_dim %ld out of range rank %ld", concatDim, rank),
        return ge::GRAPH_FAILED);

    int64_t outerSize = 1;
    int64_t innerSize = 1;
    for (int64_t d = 0; d < concatDim; ++d) {
        outerSize *= (rank == 1 && firstShape.GetDimNum() == 0) ? 1 : firstShape.GetDim(static_cast<size_t>(d));
    }
    for (int64_t d = concatDim + 1; d < rank; ++d) {
        innerSize *= firstShape.GetDim(static_cast<size_t>(d));
    }
    if (outerSize <= 0) {
        outerSize = 1;
    }
    if (innerSize <= 0) {
        innerSize = 1;
    }

    ConcatDTilingData* tiling = context->GetTilingData<ConcatDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = ConcatDTilingData{};

    int64_t outConcatSize = 0;
    for (int64_t i = 0; i < inputNum; ++i) {
        const gert::StorageShape* storage = context->GetDynamicInputShape(0, static_cast<size_t>(i));
        if (storage == nullptr) {
            storage = context->GetInputShape(static_cast<size_t>(i));
        }
        OP_CHECK_NULL_WITH_CONTEXT(context, storage);
        const gert::Shape& shape = storage->GetStorageShape();
        int64_t csize = 1;
        if (shape.GetDimNum() == 0) {
            csize = 1;
        } else {
            csize = shape.GetDim(static_cast<size_t>(concatDim));
        }
        if (csize < 0) {
            csize = 0;
        }
        tiling->concatOffset[i] = outConcatSize;
        tiling->concatSize[i] = csize;
        outConcatSize += csize;
    }

    // 以输出 shape 为准校准（避免动态输入连跑时 host 输入 shape 被污染）
    const gert::StorageShape* outStorage = context->GetOutputShape(0);
    if (outStorage != nullptr) {
        const gert::Shape& outShape = outStorage->GetStorageShape();
        if (static_cast<int64_t>(outShape.GetDimNum()) > concatDim) {
            const int64_t realOutCat = outShape.GetDim(static_cast<size_t>(concatDim));
            if (realOutCat > 0 && realOutCat != outConcatSize) {
                // 输入 shape 异常：尽量用输出反推无法得到各段长度，但 total 必须正确
                outConcatSize = realOutCat;
            }
        }
    }
    const int64_t totalNum = outerSize * outConcatSize * innerSize;
    const int64_t isFlat = (outerSize == 1) ? 1 : 0;

    int64_t budget = static_cast<int64_t>(ubSize) - UB_RESERVE;
    if (budget < UB_BLOCK * 8) {
        budget = static_cast<int64_t>(ubSize) / 2;
    }
    int64_t maxElems = budget / (BUFFER_NUM * dtypeSize);
    const int64_t alignElems = UB_BLOCK / dtypeSize;
    if (alignElems > 0) {
        maxElems = FloorAlign(maxElems, alignElems);
    }
    if (maxElems < alignElems) {
        maxElems = alignElems > 0 ? alignElems : 1;
    }
    // 限制过大 UB，避免申请失败
    constexpr int64_t kMaxUbElems = 65536;
    if (maxElems > kMaxUbElems) {
        maxElems = kMaxUbElems;
    }

    int64_t workUnits = isFlat ? (totalNum > 0 ? totalNum : 1) : outerSize;
    // 每核至少处理一定量，避免小 shape 过度分核；虚拟核/少核场景也能覆盖全部数据
    constexpr int64_t kMinBlockElems = 64;
    int64_t usedCores = coreNum;
    if (usedCores < 1) {
        usedCores = 1;
    }
    int64_t blockFactor = CeilDiv(workUnits, usedCores);
    if (blockFactor < kMinBlockElems && workUnits > 0) {
        blockFactor = workUnits < kMinBlockElems ? workUnits : kMinBlockElems;
    }
    if (blockFactor < 1) {
        blockFactor = 1;
    }
    usedCores = CeilDiv(workUnits, blockFactor);
    if (usedCores < 1) {
        usedCores = 1;
    }

    int64_t ubFactor = maxElems;
    if (isFlat) {
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
    } else {
        // 非 flat：按「一行内一段」切分，尽量吃满 inner*concat 连续块
        const int64_t rowElems = outConcatSize * innerSize;
        if (ubFactor > rowElems && rowElems > 0) {
            ubFactor = rowElems;
        }
    }
    if (alignElems > 0) {
        ubFactor = FloorAlign(ubFactor, alignElems);
        if (ubFactor < alignElems) {
            ubFactor = alignElems;
        }
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->inputNum = inputNum;
    tiling->outerSize = outerSize;
    tiling->innerSize = innerSize;
    tiling->outConcatSize = outConcatSize;
    tiling->usedCoreNum = usedCores;
    tiling->isFlat = isFlat;
    tiling->dtypeSize = dtypeSize;
    tiling->concatDim = concatDim;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    uint64_t tilingKey = 0;
    if (dtypeSize == 2) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0);
    } else if (dtypeSize == 4) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1);
    } else if (dtypeSize == 1) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_3);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};

IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} // namespace optiling
