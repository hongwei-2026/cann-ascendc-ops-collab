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

namespace NsStridedSliceGrad {

using namespace AscendC;

constexpr int64_t SSG_TILE = 2048;

template <typename T>
class StridedSliceGrad {
public:
    __aicore__ inline StridedSliceGrad() {}

    __aicore__ inline void Init(
        GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
        const StridedSliceGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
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
    (void)shape;
    (void)begin;
    (void)end;
    (void)strides;
    rank_ = tilingData->rank;
    totalY_ = tilingData->totalY;
    totalDy_ = tilingData->totalDy;
    ubFactor_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : SSG_TILE;
    for (int64_t i = 0; i < STRIDED_SLICE_GRAD_MAX_RANK; ++i) {
        outStride_[i] = tilingData->outStride[i];
        begin_[i] = tilingData->begin[i];
        stride_[i] = tilingData->stride[i];
        selStride_[i] = tilingData->selStride[i];
        isShrink_[i] = tilingData->isShrink[i];
    }
    dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dy), totalDy_ > 0 ? totalDy_ : 1);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalY_ > 0 ? totalY_ : 1);
    pipe_.InitBuffer(clearBuf_, ubFactor_ * static_cast<int64_t>(sizeof(T)));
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
    ClearY();
    ScatterDy();
}

} // namespace NsStridedSliceGrad
#endif
