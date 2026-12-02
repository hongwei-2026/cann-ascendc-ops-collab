/*!
 * \file strided_slice_grad.h
 * \brief 910B 正确性基线：单核向量清零 + 标量 scatter（无 SyncAll）。
 */

#ifndef STRIDEDSLICEGRAD_H
#define STRIDEDSLICEGRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "strided_slice_grad_tiling_data.h"
#include "strided_slice_grad_tiling_key.h"
#define SSG_PARSE_SCOPE __aicore__
// BEGIN SSG NORMALIZER: same bytes as op_host/strided_slice_grad_parse.h after newline normalization
/*!
 * \file strided_slice_grad_parse.h
 * \brief TF 风格 StridedSlice 参数归一化（含 mask）。
 */

#ifndef STRIDED_SLICE_GRAD_PARSE_H
#define STRIDED_SLICE_GRAD_PARSE_H

#include <cstdint>

#ifndef SSG_PARSE_SCOPE
#define SSG_PARSE_SCOPE
#endif

namespace ops {

constexpr int64_t kSsgMaxRank = 8;

struct SsgNorm {
    SSG_PARSE_SCOPE inline SsgNorm() {}
    int64_t rank = 0;
    int64_t outShape[kSsgMaxRank] = {};
    int64_t begin[kSsgMaxRank] = {};
    int64_t stride[kSsgMaxRank] = {};
    int64_t size[kSsgMaxRank] = {};
    int64_t isShrink[kSsgMaxRank] = {};
    int64_t totalY = 0;
    int64_t totalDy = 0;
};

SSG_PARSE_SCOPE inline int64_t SsgCeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

SSG_PARSE_SCOPE inline int64_t SsgClamp(int64_t v, int64_t lo, int64_t hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

SSG_PARSE_SCOPE inline bool NormalizeStridedSlice(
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
        // 全 shrink：dy 是标量
        out.totalDy = 1;
    }
    if (dyEmpty) {
        out.totalDy = 0;
    }
    return true;
}

} // namespace ops

#endif
// END SSG NORMALIZER
#undef SSG_PARSE_SCOPE

namespace NsStridedSliceGrad {

using namespace AscendC;

constexpr int64_t SSG_TILE = 2048;

template <typename I>
__aicore__ inline void ReadIndexValues(GM_ADDR address, int64_t count, int64_t* values)
{
    GlobalTensor<I> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(address), count > 0 ? count : 1);
    for (int64_t i = 0; i < count; ++i) {
        values[i] = static_cast<int64_t>(tensor.GetValue(i));
    }
}

template <typename T>
class StridedSliceGrad {
public:
    __aicore__ inline StridedSliceGrad() {}

    __aicore__ inline void Init(
        GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
        const StridedSliceGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadMapping(const ops::SsgNorm& norm);
    __aicore__ inline void ClearY();
    __aicore__ inline void ScatterDy();
    __aicore__ inline int64_t MapDyToY(int64_t dyIndex) const;
    __aicore__ inline int64_t AlignUp(int64_t n, int64_t a) const
    {
        return (n + a - 1) / a * a;
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> clearBuf_;
    GlobalTensor<T> dyGm_;
    GlobalTensor<T> yGm_;

    int64_t rank_ = 0;
    int64_t totalY_ = 0;
    int64_t totalDy_ = 0;
    int64_t ubFactor_ = SSG_TILE;
    bool valid_ = false;
    int64_t outStride_[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t begin_[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t stride_[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t selStride_[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t isShrink_[STRIDED_SLICE_GRAD_MAX_RANK] = {};
};

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Init(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
    const StridedSliceGradTilingData* tilingData)
{
    rank_ = tilingData->rank;
    totalY_ = tilingData->totalY;
    totalDy_ = tilingData->totalDy;
    ubFactor_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : SSG_TILE;
    dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dy), totalDy_ > 0 ? totalDy_ : 1);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalY_ > 0 ? totalY_ : 1);
    pipe_.InitBuffer(clearBuf_, ubFactor_ * static_cast<int64_t>(sizeof(T)));
    int64_t shapeValues[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t beginValues[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t endValues[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    int64_t strideValues[STRIDED_SLICE_GRAD_MAX_RANK] = {};
    const int64_t specs = tilingData->numSpecs;
    if (rank_ < 0 || rank_ > STRIDED_SLICE_GRAD_MAX_RANK || specs < 0 || specs > STRIDED_SLICE_GRAD_MAX_RANK) {
        return;
    }
    if (tilingData->indexBytes == 8) {
        ReadIndexValues<int64_t>(shape, rank_, shapeValues);
        ReadIndexValues<int64_t>(begin, specs, beginValues);
        ReadIndexValues<int64_t>(end, specs, endValues);
        ReadIndexValues<int64_t>(strides, specs, strideValues);
    } else if (tilingData->indexBytes == 4) {
        ReadIndexValues<int32_t>(shape, rank_, shapeValues);
        ReadIndexValues<int32_t>(begin, specs, beginValues);
        ReadIndexValues<int32_t>(end, specs, endValues);
        ReadIndexValues<int32_t>(strides, specs, strideValues);
    } else {
        return;
    }
    for (int64_t i = 0; i < rank_; ++i) {
        if (shapeValues[i] != tilingData->outShape[i]) {
            return;
        }
    }
    ops::SsgNorm norm;
    if (!ops::NormalizeStridedSlice(shapeValues, rank_, beginValues, endValues, strideValues, specs,
            tilingData->beginMask, tilingData->endMask, tilingData->ellipsisMask, tilingData->newAxisMask,
            tilingData->shrinkAxisMask, norm) || norm.totalY != totalY_ || norm.totalDy != totalDy_) {
        return;
    }
    LoadMapping(norm);
    valid_ = true;
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::LoadMapping(const ops::SsgNorm& norm)
{
    int64_t outRunning = 1;
    int64_t selectedRunning = 1;
    for (int64_t i = rank_ - 1; i >= 0; --i) {
        outStride_[i] = outRunning;
        outRunning *= norm.outShape[i];
        begin_[i] = norm.begin[i];
        stride_[i] = norm.stride[i];
        isShrink_[i] = norm.isShrink[i];
        selStride_[i] = norm.isShrink[i] ? 0 : selectedRunning;
        if (!norm.isShrink[i]) {
            selectedRunning *= norm.size[i] > 0 ? norm.size[i] : 1;
        }
    }
}

template <typename T>
__aicore__ inline int64_t StridedSliceGrad<T>::MapDyToY(int64_t dyIndex) const
{
    int64_t rem = dyIndex;
    int64_t outLinear = 0;
    for (int64_t d = 0; d < rank_; ++d) {
        int64_t coord = begin_[d];
        if (isShrink_[d] == 0) {
            const int64_t step = selStride_[d] > 0 ? selStride_[d] : 1;
            const int64_t idx = rem / step;
            rem = rem % step;
            coord = begin_[d] + idx * stride_[d];
        }
        outLinear += coord * outStride_[d];
    }
    return outLinear;
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ClearY()
{
    if (totalY_ <= 0 || GetBlockIdx() != 0) {
        return;
    }
    LocalTensor<T> buf = clearBuf_.Get<T>();
    for (int64_t off = 0; off < totalY_; off += ubFactor_) {
        const int64_t n = totalY_ - off > ubFactor_ ? ubFactor_ : (totalY_ - off);
        const int64_t align = AlignUp(n, 32 / static_cast<int64_t>(sizeof(T)));
        Duplicate(buf, static_cast<T>(0), static_cast<uint32_t>(align));
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams p{1, static_cast<uint32_t>(n * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(yGm_[off], buf, p);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ScatterDy()
{
    if (totalDy_ <= 0 || GetBlockIdx() != 0) {
        return;
    }
    // ClearY 的 MTE3 写 GM 与后续标量 SetValue 之间需要 MTE3→S 同步
    event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(evt);
    WaitFlag<HardEvent::MTE3_S>(evt);
    for (int64_t i = 0; i < totalDy_; ++i) {
        const int64_t yIndex = MapDyToY(i);
        if (yIndex < 0 || yIndex >= totalY_) {
            continue;
        }
        yGm_.SetValue(yIndex, dyGm_.GetValue(i));
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Process()
{
    if (!valid_) {
        return;
    }
    ClearY();
    ScatterDy();
}

} // namespace NsStridedSliceGrad
#endif
