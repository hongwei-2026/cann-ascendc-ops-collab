/*!
 * \file concat_d.h
 * \brief ConcatD kernel
 *
 * host tiling 提供 inputNum / outer / inner / concatDim / 分核参数。
 * 各输入 concat 轴长度优先从 ListTensorDesc::GetDesc 读取（避免 host shape 污染），
 * 失败再回退 tiling.concatSize。
 */

#ifndef CONCATD_H
#define CONCATD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ConcatD {
public:
    __aicore__ inline ConcatD(){};
    __aicore__ inline void Init(GM_ADDR input_values, GM_ADDR output_data, const ConcatDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopySegment(GlobalTensor<T>& srcGm, int64_t srcOffset, int64_t dstOffset, int64_t count);
    __aicore__ inline void ProcessFlat();
    __aicore__ inline void ProcessOuter();
    __aicore__ inline int64_t DescConcatSize(uint32_t index);

private:
    TPipe pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> queue_;
    ListTensorDesc inputList_;
    TensorDesc<T> tensorDesc_;
    uint64_t shapeBuf_[8] = {0};
    GlobalTensor<T> outputGm_;
    GlobalTensor<T> srcGm_;

    int64_t blockIdx_ = 0;
    int64_t usedCoreNum_ = 1;
    int64_t blockFactor_ = 1;
    int64_t ubFactor_ = 1;
    int64_t inputNum_ = 0;
    int64_t outerSize_ = 1;
    int64_t innerSize_ = 1;
    int64_t outConcatSize_ = 0;
    int64_t totalNum_ = 0;
    int64_t isFlat_ = 1;
    int64_t concatDim_ = 0;
    int64_t concatSize_[CONCAT_D_MAX_INPUT] = {0};
    int64_t concatOffset_[CONCAT_D_MAX_INPUT] = {0};
    int64_t prefixElems_[CONCAT_D_MAX_INPUT + 1] = {0};
};

template <typename T>
__aicore__ inline int64_t ConcatD<T>::DescConcatSize(uint32_t index)
{
    inputList_.GetDesc(tensorDesc_, index);
    const uint64_t dim = tensorDesc_.GetDim();
    if (dim == 0) {
        return 1;
    }
    int64_t axis = concatDim_;
    if (axis < 0) {
        axis += static_cast<int64_t>(dim);
    }
    if (axis < 0 || static_cast<uint64_t>(axis) >= dim) {
        axis = 0;
    }
    return static_cast<int64_t>(tensorDesc_.GetShape(static_cast<uint32_t>(axis)));
}

template <typename T>
__aicore__ inline void ConcatD<T>::Init(GM_ADDR input_values, GM_ADDR output_data, const ConcatDTilingData* tilingData)
{
    blockIdx_ = GetBlockIdx();
    usedCoreNum_ = tilingData->usedCoreNum > 0 ? tilingData->usedCoreNum : 1;
    blockFactor_ = tilingData->blockFactor > 0 ? tilingData->blockFactor : 1;
    ubFactor_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : 1;
    outerSize_ = tilingData->outerSize > 0 ? tilingData->outerSize : 1;
    innerSize_ = tilingData->innerSize > 0 ? tilingData->innerSize : 1;
    isFlat_ = tilingData->isFlat;
    concatDim_ = tilingData->concatDim;

    inputNum_ = tilingData->inputNum;
    if (inputNum_ < 1) {
        inputNum_ = 1;
    }
    if (inputNum_ > CONCAT_D_MAX_INPUT) {
        inputNum_ = CONCAT_D_MAX_INPUT;
    }

    inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(input_values));
    tensorDesc_.SetShapeAddr(&shapeBuf_[0]);

    prefixElems_[0] = 0;
    int64_t offset = 0;
    int64_t descSum = 0;
    int64_t tilingSum = 0;
    for (int64_t i = 0; i < inputNum_; ++i) {
        const int64_t tilingCs = tilingData->concatSize[i] > 0 ? tilingData->concatSize[i] : 0;
        tilingSum += tilingCs;
        int64_t descCs = 0;
        // GetDesc 在部分场景可用；失败时 descCs 保持 0
        descCs = DescConcatSize(static_cast<uint32_t>(i));
        if (descCs < 0) {
            descCs = 0;
        }
        descSum += descCs;
        concatSize_[i] = tilingCs;
        concatOffset_[i] = tilingData->concatOffset[i];
    }

    // 若 tiling 的 concat 总和与 expected outConcat 不一致，改用 GetDesc 结果
    const int64_t expectedOutCat = tilingData->outConcatSize > 0 ? tilingData->outConcatSize : tilingSum;
    bool useDesc = false;
    if (tilingSum != expectedOutCat && descSum == expectedOutCat && descSum > 0) {
        useDesc = true;
    }
    // 也处理 host 污染：tilingSum 很大但 descSum 更合理
    if (!useDesc && descSum > 0 && tilingSum != descSum &&
        (tilingData->totalNum > 0 && descSum * outerSize_ * innerSize_ == tilingData->totalNum)) {
        useDesc = true;
    }
    if (!useDesc && descSum > 0 && tilingSum != descSum) {
        // 最后手段：若 desc 各值都 >0 且与 tiling 首项异常（tiling[0]==descSum）则用 desc
        if (tilingData->concatSize[0] == descSum || tilingData->concatSize[0] == expectedOutCat) {
            useDesc = true;
        }
    }

    if (useDesc) {
        offset = 0;
        for (int64_t i = 0; i < inputNum_; ++i) {
            int64_t descCs = DescConcatSize(static_cast<uint32_t>(i));
            if (descCs < 0) {
                descCs = 0;
            }
            concatSize_[i] = descCs;
            concatOffset_[i] = offset;
            offset += descCs;
            prefixElems_[i + 1] = prefixElems_[i] + descCs * innerSize_;
        }
        outConcatSize_ = offset;
        totalNum_ = outerSize_ * outConcatSize_ * innerSize_;
    } else {
        offset = 0;
        for (int64_t i = 0; i < inputNum_; ++i) {
            if (concatSize_[i] < 0) {
                concatSize_[i] = 0;
            }
            concatOffset_[i] = offset;
            offset += concatSize_[i];
            prefixElems_[i + 1] = prefixElems_[i] + concatSize_[i] * innerSize_;
        }
        outConcatSize_ = offset > 0 ? offset : tilingData->outConcatSize;
        totalNum_ = tilingData->totalNum > 0 ? tilingData->totalNum : (outerSize_ * outConcatSize_ * innerSize_);
    }

    // 小 shape：若 tiling 分核过细，按本核实际 total 重新覆盖本核区间（不改 usedCoreNum，避免越界）
    if (isFlat_ != 0 && totalNum_ > 0 && blockFactor_ * usedCoreNum_ < totalNum_) {
        blockFactor_ = (totalNum_ + usedCoreNum_ - 1) / usedCoreNum_;
        if (blockFactor_ < 1) {
            blockFactor_ = 1;
        }
    }

    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output_data), totalNum_ > 0 ? totalNum_ : 1);

    constexpr int32_t blockElems = static_cast<int32_t>(32 / sizeof(T));
    const int32_t bufElems = static_cast<int32_t>(ubFactor_) + blockElems;
    pipe_.InitBuffer(queue_, BUFFER_NUM, bufElems * static_cast<int32_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void ConcatD<T>::CopySegment(GlobalTensor<T>& srcGm, int64_t srcOffset, int64_t dstOffset, int64_t count)
{
    if (count <= 0) {
        return;
    }
    constexpr int32_t blockElems = static_cast<int32_t>(32 / sizeof(T));
    int64_t done = 0;
    while (done < count) {
        int64_t chunk = count - done;
        if (chunk > ubFactor_) {
            chunk = ubFactor_;
        }
        const int32_t rem = static_cast<int32_t>(chunk % blockElems);
        const uint8_t rightPad = (rem == 0) ? 0 : static_cast<uint8_t>(blockElems - rem);

        LocalTensor<T> local = queue_.AllocTensor<T>();
        DataCopyExtParams inParams = {1, static_cast<uint32_t>(chunk * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {true, 0, rightPad, static_cast<T>(0)};
        DataCopyPad(local, srcGm[srcOffset + done], inParams, padParams);
        queue_.EnQue(local);

        LocalTensor<T> outLocal = queue_.DeQue<T>();
        DataCopyExtParams outParams = {1, static_cast<uint32_t>(chunk * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm_[dstOffset + done], outLocal, outParams);
        queue_.FreeTensor(outLocal);
        done += chunk;
    }
}

template <typename T>
__aicore__ inline void ConcatD<T>::ProcessFlat()
{
    if (blockIdx_ >= usedCoreNum_ || totalNum_ <= 0 || inputNum_ <= 0) {
        return;
    }
    const int64_t start = blockIdx_ * blockFactor_;
    if (start >= totalNum_) {
        return;
    }
    int64_t end = start + blockFactor_;
    if (end > totalNum_) {
        end = totalNum_;
    }

    int64_t tensorIdx = 0;
    while (tensorIdx + 1 < inputNum_ && start >= prefixElems_[tensorIdx + 1]) {
        ++tensorIdx;
    }

    int64_t pos = start;
    while (pos < end && tensorIdx < inputNum_) {
        const int64_t localElem = pos - prefixElems_[tensorIdx];
        const int64_t tensorElems = concatSize_[tensorIdx] * innerSize_;
        int64_t remainInTensor = tensorElems - localElem;
        if (remainInTensor <= 0) {
            ++tensorIdx;
            continue;
        }
        const int64_t remainInBlock = end - pos;
        const int64_t copyNum = remainInTensor < remainInBlock ? remainInTensor : remainInBlock;

        srcGm_.SetGlobalBuffer(inputList_.GetDataPtr<T>(static_cast<uint32_t>(tensorIdx)),
            tensorElems > 0 ? tensorElems : 1);
        CopySegment(srcGm_, localElem, pos, copyNum);
        pos += copyNum;
        if (pos >= prefixElems_[tensorIdx + 1]) {
            ++tensorIdx;
        }
    }
}

template <typename T>
__aicore__ inline void ConcatD<T>::ProcessOuter()
{
    if (blockIdx_ >= usedCoreNum_ || outerSize_ <= 0 || inputNum_ <= 0) {
        return;
    }
    const int64_t rowStart = blockIdx_ * blockFactor_;
    if (rowStart >= outerSize_) {
        return;
    }
    int64_t rowEnd = rowStart + blockFactor_;
    if (rowEnd > outerSize_) {
        rowEnd = outerSize_;
    }

    for (int64_t row = rowStart; row < rowEnd; ++row) {
        for (int64_t i = 0; i < inputNum_; ++i) {
            const int64_t csize = concatSize_[i];
            if (csize <= 0) {
                continue;
            }
            const int64_t segElems = csize * innerSize_;
            const int64_t srcOffset = row * segElems;
            const int64_t dstOffset = row * outConcatSize_ * innerSize_ + concatOffset_[i] * innerSize_;
            srcGm_.SetGlobalBuffer(inputList_.GetDataPtr<T>(static_cast<uint32_t>(i)),
                (outerSize_ * segElems) > 0 ? (outerSize_ * segElems) : 1);
            CopySegment(srcGm_, srcOffset, dstOffset, segElems);
        }
    }
}

template <typename T>
__aicore__ inline void ConcatD<T>::Process()
{
    if (isFlat_ != 0) {
        ProcessFlat();
    } else {
        ProcessOuter();
    }
}

} // namespace NsConcatD
#endif // CONCATD_H
