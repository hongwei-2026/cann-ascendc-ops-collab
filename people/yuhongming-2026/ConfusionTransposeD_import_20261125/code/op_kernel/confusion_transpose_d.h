/*!
 * \file confusion_transpose_d.h
 * \brief ConfusionTransposeD 算子 kernel 类定义
 */

#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t BLOCK_BYTES = 32;

template <typename T>
class ConfusionTransposeD {
public:
    __aicore__ inline ConfusionTransposeD(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t MapSrcIndex(int64_t dstIndex) const;
    __aicore__ inline void CopyIdentity();
    __aicore__ inline void ProcessGeneral();
    __aicore__ inline void ProcessTile(int64_t dstOffset, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;

    int64_t totalNum_ = 0;
    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubFactor_ = 0;
    int64_t dimNum_ = 0;
    int64_t isIdentity_ = 0;
    int64_t dstStrides_[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
    int64_t perm_[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
    int64_t srcStrides_[CONFUSION_TRANSPOSE_D_MAX_DIM] = {0};
};

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::Init(
    GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t blockFactor = tilingData->blockFactor;
    totalNum_ = tilingData->totalNum;

    blockOffset_ = blockIdx * blockFactor;
    int64_t remain = totalNum_ - blockOffset_;
    blockLength_ = remain > blockFactor ? blockFactor : (remain > 0 ? remain : 0);
    ubFactor_ = tilingData->ubFactor;
    dimNum_ = tilingData->dimNum;
    isIdentity_ = tilingData->isIdentity;

    for (int64_t i = 0; i < CONFUSION_TRANSPOSE_D_MAX_DIM; ++i) {
        perm_[i] = tilingData->perm[i];
        srcStrides_[i] = tilingData->srcStrides[i];
    }

    if (dimNum_ > 0) {
        dstStrides_[dimNum_ - 1] = 1;
        for (int64_t i = dimNum_ - 2; i >= 0; --i) {
            dstStrides_[i] = dstStrides_[i + 1] * tilingData->dstShape[i + 1];
        }
    }

    inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    if (blockLength_ <= 0) {
        return;
    }

    int64_t tileLen = ubFactor_ > 0 ? ubFactor_ : blockLength_;
    if (tileLen <= 0) {
        tileLen = 1;
    }
    constexpr int64_t kMaxQueueBytes = 96 * 1024;
    int64_t maxTileByUb = kMaxQueueBytes / (BUFFER_NUM * static_cast<int64_t>(sizeof(T)));
    if (maxTileByUb < 1) {
        maxTileByUb = 1;
    }
    if (tileLen > maxTileByUb) {
        tileLen = maxTileByUb;
        ubFactor_ = tileLen;
    }
    int64_t alignNum = BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    if (alignNum < 1) {
        alignNum = 1;
    }
    int64_t tileLenAlign = ((tileLen + alignNum - 1) / alignNum) * alignNum;

    pipe.InitBuffer(inQueue, BUFFER_NUM, tileLenAlign * sizeof(T));
    pipe.InitBuffer(outQueue, BUFFER_NUM, tileLenAlign * sizeof(T));
}

template <typename T>
__aicore__ inline int64_t ConfusionTransposeD<T>::MapSrcIndex(int64_t dstIndex) const
{
    int64_t remain = dstIndex;
    int64_t srcIndex = 0;
    for (int64_t i = 0; i < dimNum_; ++i) {
        int64_t coord = 0;
        if (dstStrides_[i] > 0) {
            coord = remain / dstStrides_[i];
            remain = remain - coord * dstStrides_[i];
        }
        srcIndex += coord * srcStrides_[perm_[i]];
    }
    return srcIndex;
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::CopyIdentity()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t processed = 0;
    while (processed < blockLength_) {
        int64_t current = blockLength_ - processed;
        if (ubFactor_ > 0 && current > ubFactor_) {
            current = ubFactor_;
        }
        int64_t gmOffset = blockOffset_ + processed;

        LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
        DataCopyExtParams inParams;
        inParams.blockCount = 1;
        inParams.blockLen = static_cast<uint32_t>(current * sizeof(T));
        inParams.srcStride = 0;
        inParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inLocal, inputGM[gmOffset], inParams, padParams);
        inQueue.EnQue(inLocal);
        inLocal = inQueue.DeQue<T>();

        LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
        int64_t alignNum = BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
        if (alignNum < 1) {
            alignNum = 1;
        }
        int64_t currentAlign = ((current + alignNum - 1) / alignNum) * alignNum;
        DataCopy(outLocal, inLocal, currentAlign);
        outQueue.EnQue(outLocal);
        inQueue.FreeTensor(inLocal);

        outLocal = outQueue.DeQue<T>();
        DataCopyExtParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = static_cast<uint32_t>(current * sizeof(T));
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(outputGM[gmOffset], outLocal, outParams);
        outQueue.FreeTensor(outLocal);

        processed += current;
    }
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::ProcessTile(int64_t dstOffset, int64_t currentNum)
{
    LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
    for (int64_t i = 0; i < currentNum; ++i) {
        int64_t srcIndex = MapSrcIndex(dstOffset + i);
        outLocal.SetValue(i, inputGM.GetValue(srcIndex));
    }
    outQueue.EnQue(outLocal);
    outLocal = outQueue.DeQue<T>();

    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad(outputGM[dstOffset], outLocal, outParams);
    outQueue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::ProcessGeneral()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t processed = 0;
    while (processed < blockLength_) {
        int64_t current = blockLength_ - processed;
        if (ubFactor_ > 0 && current > ubFactor_) {
            current = ubFactor_;
        }
        ProcessTile(blockOffset_ + processed, current);
        processed += current;
    }
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    if (isIdentity_ != 0) {
        CopyIdentity();
    } else {
        ProcessGeneral();
    }
}

} // namespace NsConfusionTransposeD
#endif // CONFUSIONTRANSPOSED_H
