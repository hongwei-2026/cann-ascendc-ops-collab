/*!
 * \file strided_slice_grad_tiling.cpp
 * \brief 读取 shape/begin/end/strides + mask，归一化后写入 tiling；单核。
 */

#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"

// 平台工程无独立 parse.h 槽位：内联 Normalize（与 workdir parse.h 同语义）
namespace ops {
constexpr int64_t kSsgMaxRank = 8;
struct SsgNorm {
    int64_t rank = 0;
    int64_t outShape[kSsgMaxRank] = {};
    int64_t begin[kSsgMaxRank] = {};
    int64_t stride[kSsgMaxRank] = {};
    int64_t size[kSsgMaxRank] = {};
    int64_t isShrink[kSsgMaxRank] = {};
    int64_t totalY = 0;
    int64_t totalDy = 0;
};
inline int64_t SsgCeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}
inline int64_t SsgClamp(int64_t v, int64_t lo, int64_t hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}
inline bool NormalizeStridedSlice(
    const int64_t* shape, int64_t inputRank, const int64_t* beginIn, const int64_t* endIn, const int64_t* stridesIn,
    int64_t numSpecs, int64_t beginMask, int64_t endMask, int64_t ellipsisMask, int64_t newAxisMask,
    int64_t shrinkAxisMask, SsgNorm& out)
{
    if (inputRank < 0 || inputRank > kSsgMaxRank || numSpecs < 0 || numSpecs > kSsgMaxRank) {
        return false;
    }
    for (int64_t i = 0; i < kSsgMaxRank; ++i) {
        out.outShape[i] = 0;
        out.begin[i] = 0;
        out.stride[i] = 1;
        out.size[i] = 0;
        out.isShrink[i] = 0;
    }
    if (inputRank == 0) {
        out.rank = 0;
        out.totalY = 1;
        out.totalDy = 1;
        return true;
    }
    int ellipsisBit = -1;
    for (int i = 0; i < 32; ++i) {
        if ((ellipsisMask >> i) & 1) {
            if (ellipsisBit >= 0) {
                return false;
            }
            ellipsisBit = i;
        }
    }
    int64_t effectiveSpecs = 0;
    for (int64_t i = 0; i < numSpecs; ++i) {
        if (!((newAxisMask >> i) & 1)) {
            effectiveSpecs++;
        }
    }
    if (ellipsisBit >= 0) {
        effectiveSpecs -= 1;
    }
    const int64_t ellipsisDims = (ellipsisBit >= 0) ? (inputRank - effectiveSpecs) : 0;
    if (ellipsisDims < 0) {
        return false;
    }
    int64_t finalBegin[kSsgMaxRank] = {};
    int64_t finalEnd[kSsgMaxRank] = {};
    int64_t finalStride[kSsgMaxRank] = {};
    bool isShrink[kSsgMaxRank] = {};
    for (int64_t d = 0; d < inputRank; ++d) {
        finalBegin[d] = 0;
        finalEnd[d] = shape[d];
        finalStride[d] = 1;
        isShrink[d] = false;
    }
    int64_t inDim = 0;
    for (int64_t spec = 0; spec < numSpecs; ++spec) {
        if ((newAxisMask >> spec) & 1) {
            continue;
        }
        if (ellipsisBit >= 0 && spec == ellipsisBit) {
            inDim += ellipsisDims;
            continue;
        }
        if (inDim >= inputRank) {
            return false;
        }
        int64_t b = beginIn[spec];
        int64_t e = endIn[spec];
        int64_t s = stridesIn[spec];
        if (s == 0) {
            return false;
        }
        const int64_t dimSize = shape[inDim];
        if ((beginMask >> spec) & 1) {
            b = (s > 0) ? 0 : (dimSize - 1);
        }
        if ((endMask >> spec) & 1) {
            e = (s > 0) ? dimSize : -1;
        }
        if (b < 0) {
            b += dimSize;
        }
        if (!((endMask >> spec) & 1) && e < 0) {
            e += dimSize;
        }
        if ((shrinkAxisMask >> spec) & 1) {
            b = SsgClamp(b, 0, dimSize > 0 ? dimSize - 1 : 0);
            finalBegin[inDim] = b;
            finalEnd[inDim] = b + 1;
            finalStride[inDim] = 1;
            isShrink[inDim] = true;
        } else {
            if (s > 0) {
                b = SsgClamp(b, 0, dimSize);
                e = SsgClamp(e, 0, dimSize);
            } else {
                b = SsgClamp(b, -1, dimSize - 1);
                e = SsgClamp(e, -1, dimSize - 1);
            }
            finalBegin[inDim] = b;
            finalEnd[inDim] = e;
            finalStride[inDim] = s;
            isShrink[inDim] = false;
        }
        inDim++;
    }
    out.rank = inputRank;
    out.totalY = (inputRank == 0) ? 1 : 1;
    for (int64_t d = 0; d < inputRank; ++d) {
        out.outShape[d] = shape[d];
        out.begin[d] = finalBegin[d];
        out.isShrink[d] = isShrink[d] ? 1 : 0;
        if (isShrink[d]) {
            out.stride[d] = 0;
            out.size[d] = 1;
        } else {
            out.stride[d] = finalStride[d];
            const int64_t s = finalStride[d];
            int64_t sz = 0;
            if (s > 0) {
                if (finalEnd[d] > finalBegin[d]) {
                    sz = SsgCeilDiv(finalEnd[d] - finalBegin[d], s);
                }
            } else if (s < 0) {
                if (finalBegin[d] > finalEnd[d]) {
                    sz = SsgCeilDiv(finalBegin[d] - finalEnd[d], -s);
                }
            }
            out.size[d] = sz;
        }
        out.totalY *= (shape[d] > 0 ? shape[d] : 0);
    }
    if (inputRank > 0) {
        bool empty = false;
        for (int64_t d = 0; d < inputRank; ++d) {
            if (shape[d] == 0) {
                empty = true;
            }
        }
        if (empty) {
            out.totalY = 0;
        }
    }
    out.totalDy = 1;
    bool dyEmpty = false;
    bool hasActive = false;
    for (int64_t d = 0; d < inputRank; ++d) {
        if (out.isShrink[d]) {
            continue;
        }
        hasActive = true;
        if (out.size[d] == 0) {
            dyEmpty = true;
        }
        out.totalDy *= out.size[d];
    }
    if (!hasActive) {
        out.totalDy = 1;
    }
    if (dyEmpty) {
        out.totalDy = 0;
    }
    return true;
}
} // namespace ops

#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {

constexpr int64_t kInShape = 0;
constexpr int64_t kInBegin = 1;
constexpr int64_t kInEnd = 2;
constexpr int64_t kInStrides = 3;
constexpr int64_t kInDy = 4;
constexpr int64_t kUbElems = 2048;

template <typename T>
static bool ReadInts(const gert::Tensor* tensor, int64_t* out, int64_t maxN, int64_t& n)
{
    if (tensor == nullptr) {
        return false;
    }
    n = tensor->GetShapeSize();
    if (n < 0 || n > maxN) {
        return false;
    }
    const T* data = tensor->GetData<T>();
    if (data == nullptr) {
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<int64_t>(data[i]);
    }
    return true;
}

static bool ReadIndexTensor(gert::TilingContext* context, int64_t idx, int64_t* out, int64_t maxN, int64_t& n)
{
    const gert::Tensor* tensor = context->GetInputTensor(idx);
    const auto* desc = context->GetInputDesc(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    if (desc->GetDataType() == ge::DT_INT64) {
        return ReadInts<int64_t>(tensor, out, maxN, n);
    }
    return ReadInts<int32_t>(tensor, out, maxN, n);
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    (void)ubSize;
    (void)coreNum;

    int64_t shapeVals[ops::kSsgMaxRank] = {};
    int64_t beginVals[ops::kSsgMaxRank] = {};
    int64_t endVals[ops::kSsgMaxRank] = {};
    int64_t strideVals[ops::kSsgMaxRank] = {};
    int64_t shapeN = 0;
    int64_t beginN = 0;
    int64_t endN = 0;
    int64_t strideN = 0;
    OP_CHECK_IF(
        !ReadIndexTensor(context, kInShape, shapeVals, ops::kSsgMaxRank, shapeN), OP_LOGE(context, "bad shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !ReadIndexTensor(context, kInBegin, beginVals, ops::kSsgMaxRank, beginN), OP_LOGE(context, "bad begin"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !ReadIndexTensor(context, kInEnd, endVals, ops::kSsgMaxRank, endN), OP_LOGE(context, "bad end"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !ReadIndexTensor(context, kInStrides, strideVals, ops::kSsgMaxRank, strideN), OP_LOGE(context, "bad strides"),
        return ge::GRAPH_FAILED);
    const int64_t numSpecs = std::max(std::max(beginN, endN), strideN);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t beginMask = attrs->GetAttrPointer<int64_t>(0) ? *attrs->GetAttrPointer<int64_t>(0) : 0;
    const int64_t endMask = attrs->GetAttrPointer<int64_t>(1) ? *attrs->GetAttrPointer<int64_t>(1) : 0;
    const int64_t ellipsisMask = attrs->GetAttrPointer<int64_t>(2) ? *attrs->GetAttrPointer<int64_t>(2) : 0;
    const int64_t newAxisMask = attrs->GetAttrPointer<int64_t>(3) ? *attrs->GetAttrPointer<int64_t>(3) : 0;
    const int64_t shrinkAxisMask = attrs->GetAttrPointer<int64_t>(4) ? *attrs->GetAttrPointer<int64_t>(4) : 0;

    ops::SsgNorm norm;
    OP_CHECK_IF(
        !ops::NormalizeStridedSlice(
            shapeVals, shapeN, beginVals, endVals, strideVals, numSpecs, beginMask, endMask, ellipsisMask, newAxisMask,
            shrinkAxisMask, norm),
        OP_LOGE(context, "NormalizeStridedSlice failed"), return ge::GRAPH_FAILED);

    // 若 dy 形状已知，用其元素数覆盖 totalDy（含 new_axis 后仍同元素数）
    const gert::StorageShape* dyStorage = context->GetInputShape(kInDy);
    if (dyStorage != nullptr) {
        const gert::Shape& dyShape = dyStorage->GetStorageShape();
        int64_t dyElems = 1;
        bool unknown = false;
        for (size_t i = 0; i < dyShape.GetDimNum(); ++i) {
            const int64_t d = dyShape.GetDim(i);
            if (d < 0) {
                unknown = true;
                break;
            }
            dyElems *= d;
        }
        if (!unknown && dyShape.GetDimNum() == 0) {
            dyElems = 1;
        }
        if (!unknown) {
            norm.totalDy = dyElems;
        }
    }

    StridedSliceGradTilingData* tiling = context->GetTilingData<StridedSliceGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->rank = norm.rank;
    tiling->totalY = norm.totalY;
    tiling->totalDy = norm.totalDy;
    tiling->usedCores = 1;
    tiling->dyPerCore = norm.totalDy;
    tiling->dyRemain = 0;
    tiling->clearPerCore = norm.totalY;
    tiling->clearRemain = 0;
    tiling->ubFactor = kUbElems;
    for (int64_t i = 0; i < ops::kSsgMaxRank; ++i) {
        tiling->outShape[i] = 0;
        tiling->outStride[i] = 0;
        tiling->begin[i] = 0;
        tiling->stride[i] = 0;
        tiling->size[i] = 0;
        tiling->selStride[i] = 0;
        tiling->isShrink[i] = 0;
    }
    for (int64_t i = 0; i < norm.rank; ++i) {
        tiling->outShape[i] = norm.outShape[i];
        tiling->begin[i] = norm.begin[i];
        tiling->stride[i] = norm.stride[i];
        tiling->size[i] = norm.size[i];
        tiling->isShrink[i] = norm.isShrink[i];
    }
    // outStride
    if (norm.rank > 0) {
        tiling->outStride[norm.rank - 1] = 1;
        for (int64_t i = norm.rank - 2; i >= 0; --i) {
            tiling->outStride[i] = tiling->outStride[i + 1] * tiling->outShape[i + 1];
        }
    }
    // selStride：仅非 shrink 维，从尾到头
    int64_t running = 1;
    for (int64_t i = norm.rank - 1; i >= 0; --i) {
        if (tiling->isShrink[i]) {
            tiling->selStride[i] = 0;
        } else {
            tiling->selStride[i] = running;
            running *= (tiling->size[i] > 0 ? tiling->size[i] : 1);
        }
    }

    const auto* dyDesc = context->GetInputDesc(kInDy);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDesc);
    const ge::DataType dyDt = dyDesc->GetDataType();
    tiling->dtypeBytes = static_cast<int64_t>(ge::GetSizeByDataType(dyDt));
    if (tiling->dtypeBytes <= 0) {
        tiling->dtypeBytes = 4;
    }

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = static_cast<size_t>(16) * 1024 * 1024;

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    rawTiling->SetDataSize(sizeof(StridedSliceGradTilingData));

    context->SetBlockDim(1);
    uint64_t tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_1);
    if (dyDt == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_0);
    } else if (dyDt == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForStridedSliceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct StridedSliceGradCompileInfo {};

// shape/begin/end/strides 为常量依赖：tiling 必须声明，否则 GetData 为空 → 失败/崩溃
IMPL_OP_OPTILING(StridedSliceGrad)
    .TilingInputsDataDependency({kInShape, kInBegin, kInEnd, kInStrides})
    .Tiling(StridedSliceGradTilingFunc)
    .TilingParse<StridedSliceGradCompileInfo>(TilingParseForStridedSliceGrad);

} // namespace optiling
